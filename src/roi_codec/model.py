"""Compact learned transform with a factorized, learned Laplace entropy model."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class ROICodec(nn.Module):
    stride = 16

    def __init__(self, width=48, latent_channels=64):
        super().__init__()
        self.config = dict(width=width, latent_channels=latent_channels)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, width, 5, 2, 2), nn.GELU(),
            nn.Conv2d(width, width, 5, 2, 2), nn.GELU(),
            nn.Conv2d(width, width, 5, 2, 2), nn.GELU(),
            nn.Conv2d(width, latent_channels, 5, 2, 2))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, width, 5, 2, 2, output_padding=1), nn.GELU(),
            nn.ConvTranspose2d(width, width, 5, 2, 2, output_padding=1), nn.GELU(),
            nn.ConvTranspose2d(width, width, 5, 2, 2, output_padding=1), nn.GELU(),
            nn.ConvTranspose2d(width, 1, 5, 2, 2, output_padding=1), nn.Sigmoid())
        self.mean = nn.Parameter(torch.zeros(1, latent_channels, 1, 1))
        self.log_scale = nn.Parameter(torch.zeros(1, latent_channels, 1, 1))

    def scales(self):
        return F.softplus(self.log_scale) + 0.11

    def prepare(self, image, mask):
        h, w = image.shape[-2:]
        padding = (0, (-w) % self.stride, 0, (-h) % self.stride)
        return F.pad(image, padding, mode="replicate"), F.pad(mask, padding), (h, w)

    def coarse_mask(self, mask, roi_ratio):
        coarse = F.max_pool2d(mask, self.stride, self.stride)
        if roi_ratio == 1:
            return torch.zeros_like(coarse)
        # One latent-cell margin keeps tiny nodules from disappearing at downsampling.
        return F.max_pool2d(coarse, 3, stride=1, padding=1)

    @staticmethod
    def gains(coarse, base_gain, roi_ratio):
        if not math.isfinite(base_gain) or not 0.05 <= base_gain <= 64:
            raise ValueError("base_gain must lie in [0.05,64]")
        if not math.isfinite(roi_ratio) or not 1 <= roi_ratio <= 16:
            raise ValueError("roi_ratio must lie in [1,16]")
        return base_gain * (1 + (roi_ratio - 1) * coarse)

    def forward(self, image, mask, base_gain=1.0, roi_ratio=1.0):
        image, mask, (h, w) = self.prepare(image, mask)
        coarse = self.coarse_mask(mask, roi_ratio)
        gain = self.gains(coarse, base_gain, roi_ratio)
        latent = (self.encoder(image - 0.5) - self.mean) * gain
        quantized = latent + torch.empty_like(latent).uniform_(-0.5, 0.5) if self.training else latent.round()
        scales = self.scales() * gain
        # Exact mass of a unit-width bin under a Laplace density, before finite-coder rounding.
        def cdf(value):
            normalized = value / scales
            return 0.5 + 0.5 * torch.sign(normalized) * (-torch.expm1(-normalized.abs()))
        likelihood = (cdf(quantized + 0.5) - cdf(quantized - 0.5)).clamp_min(2**-24)
        estimated_bpp = -likelihood.log2().sum() / (image.shape[0] * h * w)
        reconstruction = self.decoder(quantized / gain + self.mean)[..., :h, :w]
        return dict(reconstruction=reconstruction, estimated_bpp=estimated_bpp)
