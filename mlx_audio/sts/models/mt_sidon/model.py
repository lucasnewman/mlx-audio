"""Speaker-activity-guided dialogue extraction and restoration."""

import mlx.core as mx
import numpy as np
from mlx import nn

from mlx_audio.codec.models.dacvae.decoder import PlainDACDecoder
from mlx_audio.sts.models.dialogue_sidon.encoder import Encoder
from mlx_audio.sts.models.dialogue_sidon.frontend import extract_features, resample
from mlx_audio.sts.models.dialogue_sidon.separation import (
    SeparationResult,
    as_sts_output,
    read_mono,
)

from .activity import arrival_order, select_activity
from .config import ModelConfig
from .weights import import_weights

HOP = 480
MAX_FRAMES = 120 * 50
WINDOW_FRAMES = 30 * 50
DECODE_FRAMES = 5 * 50


def _normalize(wave):
    peak = mx.max(mx.abs(wave))
    return wave / mx.where(peak > 0, peak, 1) * 0.9


def _features(wave16):
    length = wave16.shape[0]
    padded = mx.pad(wave16, ((160, 160 + max(0, 320 - length)),))
    features, mask = extract_features(padded)
    # An odd final filterbank frame was paired with padding. The upstream
    # conditioner removes this pair before the non-causal attention layers.
    return features[:, : int(mask.sum().item())]


class SpeakerKernels(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.target = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width)
        )
        self.background = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width)
        )

    def __call__(self, x, target, background):
        x = x + self.target(x * target)
        return x + self.background(x * background)


class Readout(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.readout_dim
        self.projection = nn.Linear(config.encoder.hidden_size, dim)
        self.head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, config.latent_dim)
        )

    def __call__(self, x):
        return self.head(self.projection(x))


class Model(nn.Module):
    output_suffix = "_separated"

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config.encoder)
        self.kernels = SpeakerKernels(config.encoder.hidden_size)
        self.readout = Readout(config)
        self.decoder = PlainDACDecoder(
            config.latent_dim,
            config.decoder_channels,
            config.decoder_rates,
            exact_length=False,
        )
        self.latent_mean = mx.zeros((config.latent_dim,))
        self.latent_std = mx.ones((config.latent_dim,))
        self.silence_latent = mx.zeros((config.latent_dim,))
        self._diarizer = None

    @property
    def sample_rate(self):
        return self.config.sample_rate

    def sanitize(self, weights):
        if "vae.mean" in weights:
            return import_weights(weights, self.config)
        return weights

    @staticmethod
    def cast_predicate(key):
        # Snake nonlinearities and DAC convolutions are sensitive to reduced precision.
        return key.startswith(("encoder.", "kernels.", "readout."))

    def _probabilities(self, wave16, streaming):
        if self._diarizer is None:
            from mlx_audio.vad import load

            diarizer = load(self.config.diarizer, strict=True)
            # NVIDIA stores BF16 weights and runs inference in FP32.
            diarizer.set_dtype(mx.float32)
            self._diarizer = diarizer
        diarizer = self._diarizer
        if streaming:
            return np.asarray(diarizer.generate(_normalize(wave16)).speaker_probs)
        # MT-Sidon uses the offline head including its final upsampled group,
        # even when only part of that 80 ms group contains waveform samples.
        wave16 = mx.pad(wave16, ((0, max(0, 160 - wave16.size)),))
        mel = diarizer.preprocessor(wave16)
        x, lengths = diarizer.encoder.pre_encode(mel, mx.array([mel.shape[-1]]))
        return np.asarray(diarizer.sortformer_modules(diarizer.encoder(x, lengths))[0])

    def _window(self, wave16, probabilities, speakers=None, *, fallback=False):
        features = _features(wave16)
        channels, targets, backgrounds = select_activity(
            probabilities,
            features.shape[1],
            speakers,
            self.config.max_speakers,
            fallback=fallback,
        )
        projected = self.encoder.feature_projection(features)
        latents = {}
        for channel, target, background in zip(channels, targets, backgrounds):
            x = self.kernels(
                projected,
                mx.array(target[:, None], projected.dtype),
                mx.array(background[:, None], projected.dtype),
            )
            z = self.readout(self.encoder.encode_projected(x))[0].astype(mx.float32)
            mx.eval(z)
            latents[channel] = z
        return latents

    def _decode(self, latent, samples):
        # With context, interior pieces have the same receptive field as a
        # single decoder pass. The original DAC drops samples at the right edge.
        context = self.decoder.context_frames
        pieces = []
        for start in range(0, len(latent), DECODE_FRAMES):
            end = min(len(latent), start + DECODE_FRAMES)
            lo, hi = max(0, start - context), min(len(latent), end + context)
            raw = latent[lo:hi] * self.latent_std + self.latent_mean
            wave = self.decoder(raw[None])[0, :, 0]
            piece = wave[(start - lo) * HOP : (end - lo) * HOP]
            mx.eval(piece)
            pieces.append(piece)
        wave = mx.concatenate(pieces)
        return mx.pad(wave[:samples], ((0, max(0, samples - wave.size)),))

    def _long_recording(self, wave, probabilities):
        # The final window is shifted back to end on the last complete 20 ms
        # frame. In its overlap each speaker takes the nearer window's latent
        # whenever available, including speakers detected on only one side.
        frames = wave.size // HOP
        last = frames - WINDOW_FRAMES
        starts = [*range(0, last, WINDOW_FRAMES), last]
        tracks = {}
        previous_channels = set()
        for i, start in enumerate(starts):
            end = start + WINDOW_FRAMES
            piece = resample(
                _normalize(wave[start * HOP : end * HOP]), self.sample_rate
            )
            latents = self._window(piece, probabilities[start * 2 : end * 2])
            for channel, z in latents.items():
                if channel not in tracks:
                    tracks[channel] = np.broadcast_to(
                        np.asarray(self.silence_latent), (frames, z.shape[-1])
                    ).copy()
                lo = (
                    (starts[i - 1] + WINDOW_FRAMES - start) // 2
                    if channel in previous_channels
                    else 0
                )
                tracks[channel][start + lo : end] = np.asarray(z[lo:])
            previous_channels = set(latents)
        return [
            self._decode(mx.array(tracks[c]), frames * HOP)
            for c in arrival_order(probabilities, tracks)
        ]

    def separate(self, audio, sample_rate=None, *, speakers=None) -> SeparationResult:
        """Restore anonymous speaker tracks from a path or a samples-first array."""
        if speakers is not None and (
            type(speakers) is not int or not 1 <= speakers <= 8
        ):
            raise ValueError("speakers must be an integer between 1 and 8")
        wave, rate = read_mono(audio, sample_rate)
        wave = resample(_normalize(wave), rate, self.sample_rate)
        long = wave.size > MAX_FRAMES * HOP
        if long and speakers is not None:
            raise ValueError(
                "A known speaker count is supported for inputs up to 120 seconds"
            )
        samples = wave.size // HOP * HOP if long else wave.size
        wave = wave[:samples]
        wave16 = resample(wave, self.sample_rate)
        probabilities = self._probabilities(wave16, streaming=long)
        if long:
            tracks = self._long_recording(wave, probabilities)
        else:
            latents = self._window(wave16, probabilities, speakers, fallback=True)
            tracks = [self._decode(z, samples) for z in latents.values()]
        return SeparationResult(
            mx.stack(tracks) if tracks else mx.zeros((0, samples)), self.sample_rate
        )

    def generate(self, audio, sample_rate=None, *, speakers=None):
        return as_sts_output(self.separate(audio, sample_rate, speakers=speakers))
