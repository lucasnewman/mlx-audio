# SPDX-FileCopyrightText: Copyright 2026 Inworld AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for MLX from inworld-ai/voice-isolator.
"""Inworld Voice Isolator: 48 kHz voice isolation, offline or streaming."""

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio import audio_io
from mlx_audio.utils import get_model_path, resample_audio

from ..base import STSOutput
from .config import TRANSFORMER, ModelConfig
from .mamba import DualPathMamba
from .network import Decoder, DualPathAttention

REPO_ID = "inworld/voice-isolator"
# The released checkpoint of each mode, in the repository or a local folder.
MODE_FILES = {
    "offline": "denoiser.safetensors",
    "streaming": "denoiser_realtime.safetensors",
}
STREAM_PIECE_SECONDS = 0.5
STREAM_WINDOW_FRAMES = 600
STREAM_CROSSFADE_FRAMES = 200
_STATE_PREFIXES = ("_forward_module.", "module.", "model.", "isolator.")
_TRAINING_ONLY_PREFIXES = (
    "discriminator.",
    "disc.",
    "ema.",
    "optimizer.",
    "scheduler.",
    "enhance_decoder.",
    "decision_head.",
)


def overlap_add(frames, hop):
    """Sum frames [batch, count, size] placed ``hop`` samples apart."""
    batch, count, size = frames.shape
    groups = -(-size // hop)
    span = groups * hop
    slots = -(-count // groups)
    frames = mx.pad(frames, ((0, 0), (0, slots * groups - count), (0, span - size)))
    frames = frames.reshape(batch, slots, groups, span)
    total = (slots * groups - 1) * hop + span
    output = mx.zeros((batch, total))
    # Frames a whole span apart do not overlap, so each group is one reshape.
    for group in range(groups):
        lane = frames[:, :, group].reshape(batch, slots * span)
        offset = group * hop
        output = output + mx.pad(
            lane, ((0, 0), (offset, total - offset - slots * span))
        )
    return output[:, : (count - 1) * hop + size]


def checkpoint_path(model_path, mode="offline", revision=None, force_download=False):
    """Resolve a checkpoint file from a file, a folder or a Hub repository."""
    if mode not in MODE_FILES:
        raise ValueError(f"mode must be one of {tuple(MODE_FILES)}, got {mode!r}")
    path = Path(model_path).expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        path = get_model_path(
            str(model_path),
            revision=revision,
            force_download=force_download,
            allow_patterns=[MODE_FILES[mode]],
        )
    if (path / MODE_FILES[mode]).is_file():
        return path / MODE_FILES[mode]
    files = sorted(path.glob("*.safetensors"))
    if len(files) != 1:
        raise FileNotFoundError(f"No {MODE_FILES[mode]} checkpoint found in {path}")
    return files[0]


class Model(nn.Module):
    """Band-split dual-path network over the 48 kHz STFT.

    A two-sided checkpoint isolates recorded audio in overlapping chunks. A
    causal one streams: ``generate`` runs the stream over the clip and
    ``stream`` returns a session for audio that arrives in pieces.
    """

    output_suffix = "_isolated"

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        dim = config.width
        self._edges = config.band_edges
        self.encoders = [
            [nn.LayerNorm(2 * (end - start)), nn.Linear(2 * (end - start), dim)]
            for start, end in self._edges
        ]
        self.band_embedding = mx.zeros((len(self._edges), dim))
        choices = config.lookahead_frames_choices
        self._lookahead_index = 0
        if choices:
            positions = len(choices) + (1 if config.dual_mode else 0)
            self.lookahead_embedding = nn.Embedding(positions, dim)
            self._lookahead_index = (
                len(choices)
                if config.dual_mode
                else choices.index(config.lookahead_frames)
            )
            if config.mode_film:
                self.mode_film = nn.Embedding(
                    positions, 2 * len(config.block_types) * dim
                )
        self.blocks = [
            DualPathAttention(config) if kind == TRANSFORMER else DualPathMamba(config)
            for kind in config.block_types
        ]
        self.denoise_decoder = Decoder(config)
        self._window = mx.array(np.hanning(config.n_fft + 1)[:-1].astype(np.float32))

    @classmethod
    def from_pretrained(
        cls,
        model_path=REPO_ID,
        mode="offline",
        revision=None,
        force_download=False,
        strict=True,
    ):
        """Load a released checkpoint: its config is in the file's metadata."""
        path = checkpoint_path(model_path, mode, revision, force_download)
        weights, metadata = mx.load(str(path), return_metadata=True)
        if "config" not in metadata:
            raise ValueError(f"{path}: safetensors metadata lacks the 'config' entry")
        model = cls(ModelConfig.from_dict(json.loads(metadata["config"])))
        model.load_weights(list(model.sanitize(weights).items()), strict=strict)
        mx.eval(model.parameters())
        model.eval()
        return model

    def sanitize(self, weights):
        """Strip training wrappers and drop training-only tensors."""
        for prefix in _STATE_PREFIXES:
            if any(key.startswith(prefix) for key in weights):
                weights = {
                    (key[len(prefix) :] if key.startswith(prefix) else key): value
                    for key, value in weights.items()
                }
        return {
            key: value
            for key, value in weights.items()
            if not key.startswith(_TRAINING_ONLY_PREFIXES)
        }

    @property
    def model_quant_predicate(self):
        # This small model is kept at source precision.
        return lambda path, module: False

    @property
    def sample_rate(self):
        return self.config.sample_rate

    @property
    def offline(self):
        """Whether every frame sees its whole chunk now."""
        if self.config.dual_mode:
            return self._lookahead_index == len(self.config.lookahead_frames_choices)
        return not self.config.causal

    @property
    def lookahead_choices(self):
        """The look-ahead positions, in frames, the checkpoint trained at."""
        config = self.config
        if config.lookahead_frames_choices:
            return config.lookahead_frames_choices
        return (config.lookahead_frames,) if config.causal else ()

    @property
    def lookahead_frames(self):
        """The look-ahead in force, zero offline."""
        if not self.config.lookahead_frames_choices:
            return self.config.lookahead_frames
        if self.offline:
            return 0
        return self.config.lookahead_frames_choices[self._lookahead_index]

    def set_lookahead(self, frames):
        """Move to the trained streaming position with this look-ahead."""
        if frames not in self.lookahead_choices:
            raise ValueError(
                f"lookahead_frames must be one of {self.lookahead_choices}, "
                f"got {frames}"
            )
        if self.config.lookahead_frames_choices:
            self._lookahead_index = self.config.lookahead_frames_choices.index(frames)

    def set_offline(self):
        """Return a dual-mode checkpoint to its two-sided mode."""
        if not self.config.dual_mode:
            raise ValueError("Only a dual-mode checkpoint switches modes")
        self._lookahead_index = len(self.config.lookahead_frames_choices)

    def stft(self, audio):
        """Complex spectra [batch, bins, frames] of audio [batch, samples]."""
        n_fft, hop = self.config.n_fft, self.config.hop_length
        half = n_fft // 2
        audio = mx.pad(
            audio,
            ((0, 0), (half, half)),
            mode="reflect" if audio.shape[-1] > half else "constant",
        )
        frames = 1 + (audio.shape[-1] - n_fft) // hop
        index = mx.arange(frames)[:, None] * hop + mx.arange(n_fft)[None]
        return mx.fft.rfft(audio[:, index] * self._window).transpose(0, 2, 1)

    def istft(self, spectrum, length):
        """Audio [batch, length] of complex spectra [batch, bins, frames]."""
        n_fft, hop = self.config.n_fft, self.config.hop_length
        frames = mx.fft.irfft(spectrum.transpose(0, 2, 1), n=n_fft) * self._window
        envelope = mx.broadcast_to(mx.square(self._window), (1, frames.shape[1], n_fft))
        audio = overlap_add(frames, hop) / mx.maximum(overlap_add(envelope, hop), 1e-11)
        audio = audio[:, n_fft // 2 : n_fft // 2 + length]
        return mx.pad(audio, ((0, 0), (0, length - audio.shape[1])))

    def encode(self, spectrum):
        """Band tokens [batch, bands, frames, width] of the spectra."""
        batch, bins, frames = spectrum.shape
        spectrum = spectrum.transpose(0, 2, 1)
        components = mx.stack([spectrum.real, spectrum.imag], axis=-1)
        components = components.reshape(batch, frames, 2 * bins)
        features = mx.stack(
            [
                linear(norm(components[:, :, 2 * start : 2 * end]))
                for (start, end), (norm, linear) in zip(self._edges, self.encoders)
            ],
            axis=1,
        )
        features = features + self.band_embedding[None, :, None]
        if self.config.lookahead_frames_choices:
            features = features + self.lookahead_embedding.weight[self._lookahead_index]
        return features

    def film(self):
        """Per-block scale and shift [blocks, 2, width] of the position."""
        if not self.config.mode_film:
            return None
        return self.mode_film.weight[self._lookahead_index].reshape(
            len(self.blocks), 2, self.config.width
        )

    def correction(self, raw, spectrum):
        """The complex change of the spectrum the decoder's output encodes."""
        real, imag = spectrum.real, spectrum.imag
        mask = 2 * mx.tanh(raw[..., :2])
        components = mx.tanh(raw[..., 2:])
        norm = mx.maximum(mx.linalg.norm(components, axis=-1, keepdims=True), 1)
        residual = (
            components
            / norm
            * (self.config.correction_bound * mx.abs(spectrum)[..., None])
        )
        return (real * mask[..., 0] - imag * mask[..., 1] + residual[..., 0]) + 1j * (
            real * mask[..., 1] + imag * mask[..., 0] + residual[..., 1]
        )

    def __call__(self, audio):
        """Isolate one chunk of mono audio [batch, samples] at 48 kHz."""
        audio = audio.astype(mx.float32)
        causal = not self.offline
        spectrum = self.stft(audio)
        features = self.encode(spectrum)
        film = self.film()
        for index, block in enumerate(self.blocks):
            features = block(features, causal)
            if film is not None:
                features = features * (1 + film[index, 0]) + film[index, 1]
        raw = self.denoise_decoder(features)
        if causal and self.lookahead_frames:
            # Frame t reads the decoder's output for frame t + look-ahead.
            total = raw.shape[2]
            index = mx.minimum(mx.arange(total) + self.lookahead_frames, total - 1)
            raw = raw[:, :, index]
        return audio + self.istft(self.correction(raw, spectrum), audio.shape[-1])

    def enhance(self, audio, chunk_seconds=None, overlap_seconds=None):
        """Isolate [batch, samples] of any length in crossfaded chunks.

        The last chunk ends at the clip's end, reaching back over the one
        before it, so the tail keeps a whole chunk of context.
        """
        config = self.config
        chunk_seconds = config.chunk_seconds if chunk_seconds is None else chunk_seconds
        if overlap_seconds is None:
            overlap_seconds = config.overlap_seconds
        if not math.isfinite(chunk_seconds) or not math.isfinite(overlap_seconds):
            raise ValueError("chunk_seconds and overlap_seconds must be finite")
        chunk = int(chunk_seconds * config.sample_rate)
        if chunk < config.hop_length:
            raise ValueError("chunk_seconds is shorter than one frame")
        if overlap_seconds < 0:
            raise ValueError("overlap_seconds must not be negative")
        overlap = min(int(overlap_seconds * config.sample_rate), chunk // 2)
        length = audio.shape[-1]
        if length <= chunk:
            output = self(audio)
            mx.eval(output)
            return output
        starts = list(range(0, length - chunk, chunk - overlap)) + [length - chunk]
        output = mx.zeros((audio.shape[0], length))
        total = np.zeros(length, dtype=np.float32)
        for index, start in enumerate(starts):
            end = start + chunk
            weight = np.ones(chunk, dtype=np.float32)
            if index > 0:
                fade_in = starts[index - 1] + chunk - overlap - start
                weight[:fade_in] = 0.0
                weight[fade_in : fade_in + overlap] = np.linspace(
                    0.0, 1.0, overlap, dtype=np.float32
                )
            if overlap > 0 and end < length:
                weight[-overlap:] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            piece = self(audio[:, start:end]) * mx.array(weight)
            output = output + mx.pad(piece, ((0, 0), (start, length - end)))
            mx.eval(output)
            total[start:end] += weight
        output = output / mx.array(np.maximum(total, 1e-6))
        mx.eval(output)
        return output

    def stream(
        self,
        *,
        lookahead_frames=None,
        block_frames=4,
        cache_frames=None,
        window_frames=STREAM_WINDOW_FRAMES,
        crossfade_frames=STREAM_CROSSFADE_FRAMES,
        lengths=None,
    ):
        """Start a streaming session at 48 kHz with a causal checkpoint.

        ``push`` mono float samples in pieces of any size and receive the
        output samples that became final; ``flush`` returns the rest. The
        latency is the analysis window plus ``lookahead_frames`` frames of
        10 ms. The time attention never looks back across a window of
        ``window_frames`` frames: a second lane crossfades in over
        ``crossfade_frames`` before each boundary, which keeps a long session
        from drifting. ``window_frames=0`` turns the windows off.
        """
        from .streaming import Stream

        if not self.config.streams:
            raise ValueError(
                "This checkpoint has no streaming mode: load mode='streaming'"
            )
        if lookahead_frames is not None or self.offline:
            self.set_lookahead(
                self.lookahead_choices[0]
                if lookahead_frames is None
                else lookahead_frames
            )
        return Stream(
            self,
            block_frames=block_frames,
            cache_frames=cache_frames,
            lengths=lengths,
            window_frames=window_frames or None,
            crossfade_frames=crossfade_frames if window_frames else None,
        )

    def _isolate(self, audio, chunk_seconds, overlap_seconds, lookahead_frames):
        """Run the model over [channels, samples] at its own rate."""
        if self.config.causal or lookahead_frames is not None:
            session = self.stream(lookahead_frames=lookahead_frames)
            piece = int(STREAM_PIECE_SECONDS * self.sample_rate)
            pieces = [
                session.push(audio[:, start : start + piece])
                for start in range(0, audio.shape[1], piece)
            ]
            return np.concatenate(pieces + [session.flush()], axis=1)
        if self.config.dual_mode:
            self.set_offline()
        output = mx.array(audio)
        for _ in range(self.config.offline_passes):
            output = self.enhance(output, chunk_seconds, overlap_seconds)
        return np.array(output)

    def generate(
        self,
        audio: str | Path | np.ndarray | mx.array,
        *,
        sample_rate: int | None = None,
        output_sample_rate: int | None = None,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
        lookahead_frames: int | None = None,
        background: bool = False,
    ) -> STSOutput:
        """Isolate the voice in mono or samples-first multichannel audio.

        File inputs carry their sample rate; arrays require ``sample_rate``.
        The model runs at 48 kHz and the output returns at the input rate
        unless ``output_sample_rate`` is set. Each channel is isolated
        independently. An offline checkpoint renders overlapping chunks
        (``chunk_seconds``, ``overlap_seconds``; the checkpoint's own by
        default). A streaming checkpoint runs its causal stream over the clip
        with ``lookahead_frames`` frames of look-ahead. ``background=True``
        also returns what was removed, the input minus the voice, as
        ``audios["background"]``.
        """
        if isinstance(audio, (str, Path)):
            audio, rate = audio_io.read(str(Path(audio).expanduser()))
            if sample_rate is not None and sample_rate != rate:
                raise ValueError("sample_rate disagrees with the audio file")
            sample_rate = rate
        elif audio is None:
            raise ValueError("Input audio is required for isolation")
        if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
            raise ValueError("A positive integer sample_rate is required for arrays")
        output_sample_rate = output_sample_rate or sample_rate
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim not in (1, 2) or audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError(
                "Expected nonempty, finite audio with shape [samples] or "
                "[samples, channels]"
            )
        mono = audio.ndim == 1
        if mono:
            audio = audio[:, None]
        source = resample_audio(audio, sample_rate, self.sample_rate, axis=0)
        voice = self._isolate(
            np.ascontiguousarray(source.T, dtype=np.float32),
            chunk_seconds,
            overlap_seconds,
            lookahead_frames,
        ).T
        voice = resample_audio(voice, self.sample_rate, output_sample_rate, axis=0)
        reference = resample_audio(audio, sample_rate, output_sample_rate, axis=0)
        # Resampling may round the length differently in each direction.
        length = reference.shape[0]
        voice = np.pad(voice[:length], ((0, length - min(length, len(voice))), (0, 0)))
        outputs = {}
        if background:
            removed = reference - voice
            outputs["background"] = mx.array(removed[:, 0] if mono else removed)
        return STSOutput(
            audio=mx.array(voice[:, 0] if mono else voice),
            sample_rate=int(output_sample_rate),
            audios=outputs,
        )
