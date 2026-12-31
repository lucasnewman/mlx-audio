"""400 ms audio frontend and hybrid language model for LLaDA3.0-Live."""

import mlx.core as mx
from mlx import nn

from mlx_audio.dsp import mel_filters, stft
from mlx_audio.lm.models import bailing_moe_v3 as bailing
from mlx_audio.stt.models.qwen3_asr.config import AudioEncoderConfig
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import (
    AudioEncoderLayer,
    SinusoidalPositionEmbedding,
)


def chunk_mel(wave, n_mels=128):
    """Whisper features over one independently reflected 400 ms window."""
    spec = stft(wave, n_fft=400, hop_length=160)[:-1]
    filters = mel_filters(
        16000, 400, n_mels, norm="slaney", mel_scale="slaney", precise=True
    )
    # A short explicit reduction avoids reduced-precision matmul on Metal.
    power = (spec.abs().square()[:, None, :] * filters).sum(-1)
    log_mel = mx.maximum(power, 1e-10).log10()
    return (mx.maximum(log_mel, log_mel.max() - 8) + 4) / 4


class AudioEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = self.config = AudioEncoderConfig.from_dict(config)
        width = c.downsample_hidden_size
        self.conv1 = nn.Conv2d(1, width, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(width, width, 3, stride=2, padding=1)
        self.conv_out = nn.Linear(width * ((c.num_mel_bins + 7) // 8), c.d_model, False)
        self.position = SinusoidalPositionEmbedding(
            (2 * c.n_window + 7) // 8, c.d_model
        )
        self.layers = [AudioEncoderLayer(c) for _ in range(c.encoder_layers)]
        self.layer_norm = nn.LayerNorm(c.d_model)

    def cnn(self, wave):
        # Pad after extracting mel features. Zero audio produces nonzero log-mels.
        mel = chunk_mel(wave, self.config.num_mel_bins)
        mel = mx.pad(mel, [(0, 2 * self.config.n_window - mel.shape[0]), (0, 0)])
        x = mel.T[None, :, :, None].astype(self.conv1.weight.dtype)
        for conv in (self.conv1, self.conv2, self.conv3):
            x = nn.gelu(conv(x))
        x = self.conv_out(x.transpose(0, 2, 3, 1).flatten(2))
        return (x + self.position(x.shape[1]).astype(x.dtype))[:, :5]

    def __call__(self, wave, history):
        # Recompute bidirectional attention over positioned CNN features only.
        current = self.cnn(wave)
        x = mx.concatenate([*history, current], axis=1)
        history.append(current)
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x[:, -5:])


class Projector(nn.Module):
    def __init__(self, c):
        super().__init__()
        hidden = c["adapter_hidden_dim"]
        self.projector = [
            nn.Linear(c["d_model"], hidden),
            nn.GELU(),
            nn.Linear(hidden, c["adapter_output_dim"]),
        ]

    def __call__(self, x):
        for layer in self.projector:
            x = layer(x)
        return x


class Thinker(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config["thinker_config"]
        self.audio_encoder = AudioEncoder(c["audio_config"])
        self.multi_modal_projector = Projector(c["audio_config"])
        text = c["text_config"]
        args = bailing.ModelArgs.from_dict(text)
        self.language_model = bailing.Model(args)
        self.valid_vocab = text["self_spec_config"]["valid_vocab_size"]
        self.block_size = text["self_spec_config"]["block_size"]
        self.mask_id = text["mask_token_id"]
        channels = args.num_attention_heads * args.head_dim
        for layer in self.language_model.model.layers:
            if isinstance(layer.attention, bailing.KimiDeltaAttention):
                for name in "qkv":
                    conv = nn.Conv1d(
                        channels,
                        channels,
                        args.short_conv_kernel_size - 1,
                        groups=channels,
                        bias=False,
                    )
                    setattr(layer.attention, f"{name}_conv1d_right", conv)

    def embed(self, ids):
        return self.language_model.model.word_embeddings(mx.array([ids]))

    def encode(self, wave, history):
        return self.multi_modal_projector(self.audio_encoder(wave, history))

    def select(self, hidden):
        logits = self.language_model.lm_head(hidden)[0, :, : self.valid_vocab]
        logits[:, self.mask_id] = -float("inf")
        return mx.argmax(logits, axis=-1)

    def decode(self, embeds, cache, stop, limit, mode):
        model = self.language_model.model
        h = model(inputs_embeds=embeds, cache=cache)
        tokens = [self.select(h[:, -1:]).item()]
        while tokens[-1] != stop and len(tokens) < limit:
            if mode == "self_spec":
                from .speculative import speculate

                tokens.extend(
                    speculate(self, cache, tokens[-1], stop, limit - len(tokens))
                )
            else:
                h = model(mx.array([[tokens[-1]]]), cache=cache)
                tokens.append(self.select(h).item())
        # Commit the final token too. Every later tick attends to this boundary.
        model(mx.array([[tokens[-1]]]), cache=cache)
        mx.async_eval(*[state.state for state in cache])
        return tokens
