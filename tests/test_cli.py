"""CPU operations remain usable when the CUDA driver probe is unavailable."""
import numpy as np
from PIL import Image
import pytest
import torch
from roi_codec.cli import main
from roi_codec.model import ROICodec


def forbid_cuda_probe():
    raise AssertionError("This command must not query CUDA availability")


@pytest.mark.parametrize("arguments", [
    ["--help"], ["encode", "--help"], ["decode", "--help"],
    ["train", "--help"], ["compare", "--help"],
])
def test_help_does_not_probe_cuda(monkeypatch, arguments):
    monkeypatch.setattr(torch.cuda, "is_available", forbid_cuda_probe)
    with pytest.raises(SystemExit) as result:
        main(arguments)
    assert result.value.code == 0


def test_cpu_encode_decode_without_cuda_probe(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", forbid_cuda_probe)
    model = ROICodec(width=8, latent_channels=12).eval()
    checkpoint = tmp_path / "model.pt"
    torch.save(dict(model_config=model.config, state_dict=model.state_dict()), checkpoint)
    image = tmp_path / "input.png"
    Image.fromarray(np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)).save(image)
    encoded = tmp_path / "image.roic"
    decoded = tmp_path / "decoded.png"
    main(["encode", "--checkpoint", str(checkpoint), "--image", str(image),
          "--roi-ratio", "1", "--output", str(encoded)])
    main(["decode", "--checkpoint", str(checkpoint), "--input", str(encoded), "--output", str(decoded)])
    assert encoded.stat().st_size > 0
    with Image.open(decoded) as result:
        assert result.size == (64, 64)
        assert result.mode == "L"
