"""Versioned self-contained image payload; shared checkpoint is supplied separately."""
import hashlib
import json
import struct
import zlib
import constriction
import numpy as np
import torch
from .model import ROICodec

MAGIC = b"ROIC\x02"
ALPHABET = 4095


def model_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def entropy_parameters(model, coarse, base_gain, roi_ratio):
    gain = np.float32(base_gain) * (1 + np.float32(roi_ratio - 1) * coarse.astype(np.float32))
    # Canonical CPU float64 computation avoids GPU/CPU softplus rounding differences
    # changing the coder's integer probability tables and desynchronizing decoding.
    log_scales = model.log_scale.detach().cpu().numpy().astype(np.float64)[0, :, 0, 0]
    scales = (np.logaddexp(0.0, log_scales) + 0.11).astype(np.float32)
    return [np.ascontiguousarray((scale * gain).ravel(), dtype=np.float32) for scale in scales]


@torch.no_grad()
def compress(model, image, mask, base_gain=1.0, roi_ratio=1.0):
    if image.ndim != 4 or image.shape[:2] != (1, 1) or image.shape != mask.shape:
        raise ValueError("Expected one single-channel image and same-shaped mask")
    model.eval()
    x, m, (h, w) = model.prepare(image, mask)
    if max(h, w) > 4096 or min(h, w) < 7:
        raise ValueError("Supported image sides: 7..4096")
    coarse_tensor = model.coarse_mask(m, roi_ratio)
    gain = model.gains(coarse_tensor, base_gain, roi_ratio)
    quantized = ((model.encoder(x - 0.5) - model.mean) * gain).round()
    if not torch.isfinite(quantized).all() or quantized.abs().max() > ALPHABET:
        raise ValueError("Latent exceeds coder alphabet; reduce gain or inspect training")
    symbols = quantized[0].cpu().numpy().astype(np.int32)
    coarse = coarse_tensor[0, 0].cpu().numpy().astype(np.uint8)
    mask_bytes = b"" if roi_ratio == 1 else zlib.compress(np.packbits(coarse.ravel(), bitorder="little").tobytes(), 9)
    scales = entropy_parameters(model, coarse, base_gain, roi_ratio)
    encoder = constriction.stream.queue.RangeEncoder()
    family = constriction.stream.model.QuantizedLaplace(-ALPHABET, ALPHABET)
    for channel, scale in zip(symbols, scales):
        encoder.encode(np.ascontiguousarray(channel.ravel()), family, np.zeros_like(scale), scale)
    coded = encoder.get_compressed().astype("<u4").tobytes()
    body = mask_bytes + coded
    header = dict(shape=[h, w], latent_shape=list(symbols.shape), base_gain=float(base_gain),
                  roi_ratio=float(roi_ratio), mask_bytes=len(mask_bytes), model_sha256=model_digest(model),
                  body_sha256=hashlib.sha256(body).hexdigest())
    encoded_header = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    payload = MAGIC + struct.pack("<I", len(encoded_header)) + encoded_header + body
    return payload, dict(total_bytes=len(payload), header_bytes=len(MAGIC) + 4 + len(encoded_header),
                         mask_bytes=len(mask_bytes), entropy_bytes=len(coded))


@torch.no_grad()
def decompress(model, payload, device=None):
    model.eval()
    if not payload.startswith(MAGIC) or len(payload) < len(MAGIC) + 4:
        raise ValueError("Invalid ROI codec stream")
    header_size = struct.unpack_from("<I", payload, len(MAGIC))[0]
    offset = len(MAGIC) + 4
    if not 0 < header_size <= 8192 or len(payload) < offset + header_size:
        raise ValueError("Invalid stream header length")
    header = json.loads(payload[offset:offset + header_size])
    body = payload[offset + header_size:]
    if hashlib.sha256(body).hexdigest() != header["body_sha256"]:
        raise ValueError("Corrupt stream payload")
    if model_digest(model) != header["model_sha256"]:
        raise ValueError("Stream requires a different model checkpoint")
    h, w = header["shape"]
    if not all(isinstance(v, int) for v in (h, w)) or min(h, w) < 7 or max(h, w) > 4096:
        raise ValueError("Invalid image shape")
    channels = model.config["latent_channels"]
    lh, lw = (h + 15) // 16, (w + 15) // 16
    if header["latent_shape"] != [channels, lh, lw]:
        raise ValueError("Invalid latent shape")
    mask_size = header["mask_bytes"]
    if not isinstance(mask_size, int) or not 0 <= mask_size <= len(body):
        raise ValueError("Invalid mask size")
    if mask_size:
        expected = (lh * lw + 7) // 8
        inflater = zlib.decompressobj()
        raw = inflater.decompress(body[:mask_size], expected + 1)
        if len(raw) != expected or not inflater.eof or inflater.unused_data:
            raise ValueError("Invalid allocation map")
        coarse = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:lh * lw].reshape(lh, lw)
    else:
        if header["roi_ratio"] != 1:
            raise ValueError("Missing required allocation map")
        coarse = np.zeros((lh, lw), dtype=np.uint8)
    device = device or next(model.parameters()).device
    coarse_tensor = torch.from_numpy(coarse.astype(np.float32)).to(device)[None, None]
    gain = model.gains(coarse_tensor, header["base_gain"], header["roi_ratio"])
    coded = body[mask_size:]
    if len(coded) == 0 or len(coded) % 4:
        raise ValueError("Invalid entropy payload")
    decoder = constriction.stream.queue.RangeDecoder(np.frombuffer(coded, dtype="<u4").astype(np.uint32))
    family = constriction.stream.model.QuantizedLaplace(-ALPHABET, ALPHABET)
    scales = entropy_parameters(model, coarse, header["base_gain"], header["roi_ratio"])
    symbols = [decoder.decode(family, np.zeros_like(scale), scale).reshape(lh, lw) for scale in scales]
    latent = torch.from_numpy(np.stack(symbols).astype(np.float32)).to(device)[None] / gain + model.mean
    return model.decoder(latent)[..., :h, :w]


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ROICodec(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint
