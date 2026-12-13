import json
import math
import numpy as np
import pytest
import torch
from roi_codec.metrics import evaluate, bpp
from roi_codec.model import ROICodec
from roi_codec.bitstream import compress, decompress
from roi_codec.data import read_manifest
from roi_codec.jpeg2000 import encode, decode, match_rate


def test_metrics_identity_and_empty_roi():
    image = np.zeros((16, 16))
    result = evaluate(image, image, np.zeros_like(image))
    assert math.isinf(result["global_psnr"])
    assert result["global_ssim"] == pytest.approx(1)
    assert result["roi_psnr"] is None
    assert result["roi_ssim"] is None


def test_roi_only_error_uses_region_denominator():
    image = np.zeros((16, 16))
    mask = np.zeros_like(image, dtype=bool)
    mask[4:8, 4:8] = True
    reconstructed = image.copy()
    reconstructed[mask] = 0.5
    result = evaluate(image, reconstructed, mask)
    assert result["roi_mse"] == pytest.approx(0.25)
    assert result["global_mse"] == pytest.approx(0.25 / 16)
    assert result["roi_psnr"] == pytest.approx(6.020599913)
    assert math.isinf(result["background_psnr"])
    assert bpp(64, (16, 16)) == 2


@pytest.mark.parametrize("ratio", [1.0, 4.0])
def test_bitstream_recovers_quantized_forward_with_odd_shape(ratio):
    torch.manual_seed(1)
    model = ROICodec(width=8, latent_channels=12).eval()
    image = torch.rand(1, 1, 65, 79)
    mask = torch.zeros_like(image)
    mask[..., 31, 40] = 1
    payload, sizes = compress(model, image, mask, base_gain=1.5, roi_ratio=ratio)
    result = decompress(model, payload)
    expected = model(image, mask, 1.5, ratio)["reconstruction"]
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-7)
    assert result.shape == image.shape
    assert sum(sizes[k] for k in ("header_bytes", "mask_bytes", "entropy_bytes")) == len(payload)
    assert (sizes["mask_bytes"] == 0) == (ratio == 1)


def test_corrupt_stream_and_wrong_model_are_rejected():
    model = ROICodec(width=8, latent_channels=12).eval()
    x = torch.zeros(1, 1, 32, 32)
    payload, _ = compress(model, x, x, roi_ratio=1)
    with pytest.raises(ValueError, match="Corrupt"):
        decompress(model, payload[:-1] + bytes([payload[-1] ^ 1]))
    with torch.no_grad():
        model.mean.add_(1)
    with pytest.raises(ValueError, match="checkpoint"):
        decompress(model, payload)


def test_manifest_rejects_patient_leakage(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(images=[dict(subject_id="one", split="train"), dict(subject_id="one", split="test")])))
    with pytest.raises(ValueError, match="leakage"):
        read_manifest(path)


def test_jpeg2000_real_bytes_and_rate_search():
    image = np.random.default_rng(1).integers(0, 256, (128, 128), dtype=np.uint8)
    payload, _ = encode(image, 16)
    reconstructed, _ = decode(payload)
    assert reconstructed.shape == image.shape
    assert reconstructed.dtype == np.uint8
    rate = bpp(len(payload), image.shape)
    matched, record = match_rate(image, rate)
    assert record["achieved_bpp"] == bpp(len(matched), image.shape)
    assert record["relative_rate_error"] <= 0.02


def test_training_produces_finite_gradients():
    model = ROICodec(width=8, latent_channels=12).train()
    x = torch.rand(2, 1, 32, 32)
    mask = torch.zeros_like(x)
    mask[..., 10:15, 10:15] = 1
    result = model(x, mask, 1, 4)
    loss = result["estimated_bpp"] + 256 * (result["reconstruction"] - x).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_roi_holes_are_local_to_each_reader_nodule():
    from roi_codec.lidc import make_mask
    contours = [
        dict(reader=0, nodule="a", inclusion=True, points=[(2, 2), (12, 2), (12, 12), (2, 12)]),
        dict(reader=0, nodule="a", inclusion=False, points=[(5, 5), (9, 5), (9, 9), (5, 9)]),
        dict(reader=1, nodule="b", inclusion=True, points=[(6, 6), (7, 6), (7, 7), (6, 7)])]
    mask = make_mask((16, 16), contours)
    assert mask[3, 3]
    assert not mask[5, 5]
    assert mask[6, 6]  # Another reader's positive annotation is retained by the union rule.


def test_tiny_roi_survives_allocation_downsampling():
    model = ROICodec(width=8, latent_channels=12)
    mask = torch.zeros(1, 1, 64, 64)
    mask[..., 31, 31] = 1
    coarse = model.coarse_mask(mask, 4)
    assert coarse.sum() == 9
    assert torch.all(model.gains(coarse, 1, 4)[coarse.bool()] == 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_encoded_stream_decodes_with_cpu_model():
    torch.manual_seed(7)
    gpu = ROICodec(width=8, latent_channels=12).cuda().eval()
    # Use scales away from initialization to exercise the canonical parameter path.
    with torch.no_grad():
        gpu.log_scale.copy_(torch.randn_like(gpu.log_scale))
    cpu = ROICodec(width=8, latent_channels=12).eval()
    cpu.load_state_dict(gpu.state_dict())
    image = torch.rand(1, 1, 64, 64, device="cuda")
    mask = torch.zeros_like(image)
    mask[..., 15:18, 30:35] = 1
    payload, _ = compress(gpu, image, mask, 2, 4)
    result_gpu = decompress(gpu, payload).cpu()
    result_cpu = decompress(cpu, payload)
    torch.testing.assert_close(result_cpu, result_gpu, rtol=1e-5, atol=1e-6)
