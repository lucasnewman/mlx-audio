"""Fish Audio Realtime1-Mini automatic turn detection."""

from dataclasses import dataclass, replace

import mlx.core as mx
import numpy as np

from mlx_audio.stt.models.fish_omni.backbone import FishConfig, FishModel
from mlx_audio.stt.models.fish_omni.encoder import (
    HOP,
    OVERLAP,
    SAMPLE_RATE,
    log_mel,
    waveform,
)

from .decode import BACKGROUND, END, SILENT, VOICE, Aggregator, DecodeConfig, TurnState

CHUNK_SAMPLES = 32 * HOP


@dataclass
class TurnConfig:
    turn_token_names: list[str]
    turn_token_ids: list[int]
    state_token_ids: dict[str, int]
    audio_start_token_id: int
    audio_end_token_id: int
    turn_slot_token_id: int
    mel_calibration: dict
    decode_defaults: DecodeConfig
    chunk_encoder_frames: tuple[int, int] = (35, 39)
    chunk_frames: int = 300
    preroll_chunks: int = 4
    max_chunks: int = 2000


@dataclass
class ModelConfig(FishConfig):
    turn_detection: TurnConfig
    model_type: str = "fish_atd"


@dataclass
class ChunkResult:
    chunk: int
    ctx_chunk: int
    t_end_s: float
    raw_token: str
    aggregated_token: str
    decoded_token: str
    logits: dict[str, float]
    probs: dict[str, float]
    reset_reason: str | None = None


class Model(FishModel):
    def __call__(self, mel, prefix, playing, cache):
        """Return the eight tied-embedding logits for a single 320 ms step."""
        td = self.config.turn_detection
        start, end = td.chunk_encoder_frames
        audio = self.audio_encoder(mel)[:, start:end]
        state = td.state_token_ids["playing" if playing else "idle"]
        ids = mx.array(
            [[prefix, td.audio_start_token_id, td.audio_end_token_id, state]]
        )
        lm = self.language_model.model
        text = lm.embed_tokens(ids)
        inputs = mx.concatenate(
            [text[:, :2], audio.astype(text.dtype), text[:, 2:]], axis=1
        )
        hidden = lm(None, input_embeddings=inputs, cache=cache)
        rows = lm.embed_tokens(mx.array(td.turn_token_ids))
        return (hidden[0, -1] @ rows.T).astype(mx.float32)

    def create_streaming_session(self, **kwargs):
        return TurnSession(self, **kwargs)

    def generate(self, audio, *, playing=False, **kwargs):
        """Yield complete chunks. A callable playing(k) can specify playback per chunk."""
        pcm = waveform(audio)
        session = self.create_streaming_session(**kwargs)
        offset = 0
        while offset + session.samples_needed <= len(pcm):
            end = offset + session.samples_needed
            state = playing(session.chunk) if callable(playing) else playing
            yield session.step(pcm[offset:end], playing=state)
            offset = end


class TurnSession:
    """One independent microphone stream. Context resets keep the STFT sample clock."""

    input_sample_rate = SAMPLE_RATE

    def __init__(
        self,
        model,
        *,
        preroll_chunks=None,
        soft_reset_chunks=None,
        hard_reset_chunks=None,
        reset_quiet_chunks=None,
    ):
        self.model = model
        td = self.td = model.config.turn_detection
        self.turn_ids = dict(zip(td.turn_token_names, td.turn_token_ids, strict=True))
        self.preroll = td.preroll_chunks if preroll_chunks is None else preroll_chunks
        overrides = {
            "soft_reset_chunks": soft_reset_chunks,
            "hard_reset_chunks": hard_reset_chunks,
            "reset_quiet_chunks": reset_quiet_chunks,
        }
        self.cfg = replace(
            td.decode_defaults, **{k: v for k, v in overrides.items() if v is not None}
        )
        soft, hard = self.cfg.soft_reset_chunks, self.cfg.hard_reset_chunks
        if not 0 <= soft < hard <= td.max_chunks:
            raise ValueError("Invalid soft or hard context reset limit")
        if not 0 <= self.preroll < self.cfg.hard_reset_chunks:
            raise ValueError("Invalid preroll_chunks")
        self.reset()

    def reset(self):
        self.chunk = 0
        self.quiet = 0
        self.overlap = None
        self._reset_context(SILENT, keep_turn=False)

    def _reset_context(self, background, *, keep_turn):
        self.cache = self.model.language_model.make_cache()
        self.history = mx.zeros((self.td.chunk_frames, 128))
        self.ctx_chunk = 0
        self.background = background
        self.prefix = self.turn_ids[background]
        if not keep_turn:
            self.aggregator = Aggregator(self.cfg)
            self.turn = TurnState(self.cfg)

    @property
    def samples_needed(self):
        return CHUNK_SAMPLES + (OVERLAP if self.chunk == 0 else 0)

    def _forward(self, pcm, playing):
        cal = self.td.mel_calibration
        frames = log_mel(pcm, cal["floor"], cal["norm_offset"], cal["norm_scale"])
        self.history = mx.concatenate([self.history[frames.shape[0] :], frames])
        logits = self.model(self.history, self.prefix, playing, self.cache)
        self.prefix = self.td.turn_slot_token_id
        self.ctx_chunk += 1
        return logits

    def step(self, pcm, playing=False):
        """Supply 5,360 samples initially, then 5,120 new samples per step."""
        pcm = waveform(pcm)
        if len(pcm) != self.samples_needed:
            raise ValueError(f"Expected {self.samples_needed} samples, got {len(pcm)}")
        if not isinstance(playing, bool):
            raise TypeError("playing must be a bool")
        if self.chunk == 0:
            # The final preroll frame overlaps the first 240 real samples.
            if self.preroll:
                padded = np.pad(pcm[:OVERLAP], (self.preroll * CHUNK_SAMPLES, 0))
                for i in range(self.preroll):
                    start = i * CHUNK_SAMPLES
                    mx.eval(
                        self._forward(
                            padded[start : start + CHUNK_SAMPLES + OVERLAP], False
                        )
                    )
        else:
            pcm = np.concatenate([self.overlap, pcm])
        self.overlap = pcm[-OVERLAP:].copy()
        context = self.ctx_chunk
        scores = self._forward(pcm, playing)
        probabilities = mx.softmax(scores)
        mx.eval(scores, probabilities)
        logits = dict(zip(self.turn_ids, scores.tolist()))
        if not np.isfinite(list(logits.values())).all():
            raise FloatingPointError("Non-finite ATD logits")
        probs = {k: round(p, 5) for k, p in zip(self.turn_ids, probabilities.tolist())}
        raw = max(logits, key=logits.get)
        aggregated = self.aggregator.step(raw, probs)
        decoded = self.turn.step(aggregated)
        self.quiet = 0 if decoded in VOICE or decoded == END else self.quiet + 1
        if raw in BACKGROUND:
            self.background = raw
        reason = None
        if self.ctx_chunk >= self.cfg.hard_reset_chunks:
            reason = "hard"
        elif (
            self.ctx_chunk > self.cfg.soft_reset_chunks
            and not self.turn.active
            and self.quiet >= self.cfg.reset_quiet_chunks
        ):
            reason = "quiet"
        if reason:
            self._reset_context(self.background, keep_turn=self.turn.active)
        self.chunk += 1
        return ChunkResult(
            self.chunk - 1,
            context,
            round(self.chunk * 0.32, 2),
            raw,
            aggregated,
            decoded,
            logits,
            probs,
            reason,
        )
