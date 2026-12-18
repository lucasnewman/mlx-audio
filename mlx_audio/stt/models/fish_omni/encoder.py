"""Causal audio encoder shared by Realtime1-Mini-Thinker and ATD.

Adapted for MLX from Fish Audio's Apache-2.0 Realtime1-Mini-ATD encoder.
"""

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from mlx_audio.dsp import hanning, mel_filters, stft
from mlx_audio.lm.models.base import create_attention_mask
from mlx_audio.lm.models.cache import RotatingKVCache
from mlx_audio.utils import load_audio, promote_bfloat16_audio

SAMPLE_RATE = 16000
HOP = 160
N_FFT = 400
OVERLAP = N_FFT - HOP
BLOCK_FRAMES = 100


def waveform(audio):
    if isinstance(audio, (str, Path)):
        audio = load_audio(str(audio), sample_rate=SAMPLE_RATE)
    pcm = np.asarray(promote_bfloat16_audio(audio), dtype=np.float32)
    if pcm.ndim != 1 or not np.isfinite(pcm).all():
        raise ValueError("Expected finite mono 16 kHz PCM")
    return pcm


def log_mel(pcm, floor=-6.558402478694916, norm_offset=4.0, norm_scale=4.0):
    """Compute only complete, non-centered frames. The floor is independent of future audio."""
    spectrum = stft(
        mx.array(pcm, dtype=mx.float32),
        n_fft=N_FFT,
        hop_length=HOP,
        window=hanning(N_FFT, periodic=True),
        center=False,
    )
    filters = mel_filters(SAMPLE_RATE, N_FFT, 128, norm="slaney", mel_scale="slaney")
    mel = (mx.abs(spectrum) ** 2) @ filters.T
    return (
        mx.maximum(mx.log10(mx.maximum(mel, 1e-10)), floor) + norm_offset
    ) / norm_scale


@dataclass
class AudioConfig:
    d_model: int
    encoder_attention_heads: int
    encoder_ffn_dim: int
    encoder_layers: int
    downsample_hidden_size: int
    output_dim: int
    num_mel_bins: int = 128
    proj_hidden_dim: int | None = None
    rope_base: float = 10000.0
    attention_window_size: tuple[int, int] = (255, 0)


class AudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.d_model
        self.heads = config.encoder_attention_heads
        head_dim = dim // self.heads
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.rope = nn.RoPE(head_dim, traditional=True, base=config.rope_base)

    def __call__(self, x, mask, cache):
        def project(layer):
            return layer(x).reshape(1, x.shape[1], self.heads, -1).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q = self.rope(project(self.q_proj), offset=offset)
        k = self.rope(project(self.k_proj), offset=offset)
        v = project(self.v_proj)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.out_proj(y.transpose(0, 2, 1, 3).reshape(x.shape))


class AudioLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.d_model
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.self_attn = AudioAttention(config)
        self.final_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, dim)

    def __call__(self, x, mask, cache):
        x = x + self.self_attn(self.self_attn_layer_norm(x), mask, cache)
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


class AudioEncoder(nn.Module):
    def __init__(self, config: AudioConfig):
        super().__init__()
        left, right = config.attention_window_size
        if left < 0 or right != 0:
            raise ValueError("Expected a finite, causal audio attention window")
        self.window = left + 1
        channels = config.downsample_hidden_size
        self.conv2d1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        width = channels * ((config.num_mel_bins + 7) // 8)
        self.conv_out = nn.Linear(width, config.d_model, bias=False)
        self.layers = [AudioLayer(config) for _ in range(config.encoder_layers)]
        self.ln_post = nn.LayerNorm(config.d_model)
        hidden = config.proj_hidden_dim or config.d_model
        self.proj1 = nn.Linear(config.d_model, hidden)
        self.proj2 = nn.Linear(hidden, config.output_dim)

    def make_cache(self):
        return [RotatingKVCache(max_size=self.window) for _ in self.layers]

    def __call__(self, mel, cache=None):
        """Encode [time, mel] in independent CNN blocks, attending across blocks."""
        frames, bins = mel.shape
        blocks, tail = divmod(frames, BLOCK_FRAMES)
        tokens = blocks * 13 + (tail + 7) // 8
        if tail:
            mel = mx.pad(mel, [(0, BLOCK_FRAMES - tail), (0, 0)])
        x = mel.reshape(-1, BLOCK_FRAMES, bins, 1).transpose(0, 2, 1, 3)
        x = nn.gelu(self.conv2d1(x.astype(self.conv2d1.weight.dtype)))
        x = nn.gelu(self.conv2d2(x))
        x = nn.gelu(self.conv2d3(x))
        # PyTorch flattens channels before frequency, with time outermost.
        x = x.transpose(0, 2, 3, 1).reshape(1, -1, x.shape[3] * x.shape[1])
        x = self.conv_out(x[:, :tokens])
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(x, cache[0], window_size=self.window)
        for layer, state in zip(self.layers, cache):
            x = layer(x, mask, state)
        return self.proj2(nn.gelu(self.proj1(self.ln_post(x))))
