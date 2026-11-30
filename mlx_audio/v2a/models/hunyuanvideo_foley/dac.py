"""The DAC VAE decoder (latents at 50 Hz -> 48 kHz audio) in MLX.

Port of ``hunyuanvideo_foley/models/dac_vae`` (decode path only). Weight norm is
folded into plain kernels in the converted checkpoint.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from mlx_audio.codec.models.dacvae import DACVAEConfig

DEFAULT_DECODER_DIM = 2048
DEFAULT_DECODER_RATES = (8, 5, 4, 3, 2)


class DACDecoder(nn.Module):
    sample_rate = 48000

    def __init__(
        self,
        latent_dim=128,
        decoder_dim=DEFAULT_DECODER_DIM,
        decoder_rates=DEFAULT_DECODER_RATES,
        *,
        sample_rate=48000,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.post_quant_conv = nn.Conv1d(latent_dim, latent_dim, kernel_size=1)
        self.decoder = DACVAEConfig(
            latent_dim=latent_dim,
            decoder_dim=decoder_dim,
            decoder_rates=list(decoder_rates),
            decoder_type="plain",
        ).build_decoder()
        self.hop_length = math.prod(decoder_rates)

    def __call__(self, z):
        """Decode [batch, latent_dim, frames] into [batch, 1, frames * hop_length]."""
        x = self.post_quant_conv(z.transpose(0, 2, 1).astype(mx.float32))
        return self.decoder.decode(x).transpose(0, 2, 1)

    def decode(
        self, z: mx.array, chunk: int = 50, context: int | None = None
    ) -> mx.array:
        """Decode overlapping windows and keep the central samples from each window.

        The published checkpoint uses 16 frames of context on each side. Other
        stride schedules can require more context to cover the receptive field.
        """
        if context is None:
            context = max(16, self.decoder.context_frames)
        frames = z.shape[-1]
        if frames <= chunk + 2 * context:
            return self(z)
        hop = self.hop_length
        pieces = []
        for start in range(0, frames, chunk):
            a, b = max(0, start - context), min(frames, start + chunk + context)
            y = self(z[..., a:b])
            keep = min(chunk, frames - start)
            y = y[..., (start - a) * hop : (start - a + keep) * hop]
            mx.eval(y)
            pieces.append(y)
        return mx.concatenate(pieces, axis=-1)
