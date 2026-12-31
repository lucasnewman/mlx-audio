# SPDX-FileCopyrightText: Copyright 2026 Inworld AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for MLX from inworld-ai/voice-isolator.
"""Streaming inference: the isolated voice leaves as the audio arrives.

Every block of new frames runs once with the state carried: the time
attention's past keys, the time Mamba's recurrence and the STFT's overlap-add.
Output samples are released as soon as every frame that touches them has been
synthesized. The network runs on MLX; the signal bookkeeping around it runs in
NumPy.
"""

import mlx.core as mx
import numpy as np

from .mamba import DualPathMamba
from .network import DualPathAttention, apply_rope, attention, exclusive, rope_tables

# A lane's attention buffers start with this many slots (frames) and double.
_FIRST_SLOTS = 64


class _AttentionState:
    """One lane's time attention past for one attention block.

    Keys and values sit in buffers [rows, heads, slots, head_dim], and a key
    is rotated once, when it is written, at its slot: a slot's index is its
    rotary position. ``end`` counts the slots in use.
    """

    def __init__(self):
        self.keys = None
        self.values = None
        self.end = 0


class _AttentionCache:
    """What every attention block of a stream shares: the past each block
    may see (``frames``), the slots a lane may fill before it is compacted
    (``capacity``) and the rotary tables of every slot."""

    def __init__(self, frames: int, capacity: int, head_dim: int, window: int) -> None:
        self.frames, self.capacity, self.window = frames, capacity, window
        self.cos, self.sin = rope_tables(capacity, head_dim)

    def tables(self, start: int, stop: int) -> tuple[mx.array, mx.array]:
        """Rotary tables of slots [start, stop)."""
        return self.cos[start:stop], self.sin[start:stop]

    def mask(self, frames: int, first: int, slots: int) -> mx.array:
        """Each query sees itself and up to ``self.frames`` earlier keys.

        The trained window includes the query itself. Both limits apply to
        each frame independently of how the input was split into blocks.
        """
        positions = np.arange(slots)[None, :]
        queries = (first + np.arange(frames))[:, None]
        lag = queries - positions
        mask = (lag >= 0) & (lag <= self.frames)
        if self.window:
            mask &= lag < self.window
        return mx.array(mask)


class _MambaState:

    def __init__(self):
        self.carried = None


def _clone_states(states: list) -> list:
    """Lane B's start: the Mamba states of lane A (arrays are immutable, so
    sharing them is a copy), the attention caches empty."""
    out = []
    for state in states:
        if isinstance(state, _MambaState):
            fresh = _MambaState()
            fresh.carried = state.carried
            out.append(fresh)
        else:
            out.append(_AttentionState())
    return out


def _compact(state: _AttentionState, cache: _AttentionCache) -> None:
    """Moves the last ``cache.frames`` keys and values to the first slots,
    the keys rotated back by the distance they moved."""
    keep = min(state.end, cache.frames)
    shift = state.end - keep
    if not shift:
        return
    cos, sin = cache.tables(shift, shift + 1)
    state.keys[:, :, :keep] = apply_rope(state.keys[:, :, shift : state.end], cos, -sin)
    state.values[:, :, :keep] = state.values[:, :, shift : state.end]
    state.end = keep


def _reserve(state: _AttentionState, slots: int, capacity: int, like: mx.array) -> None:
    """Makes a lane's buffers hold at least ``slots`` slots.

    Buffers start at ``_FIRST_SLOTS`` and double, up to ``capacity``, so a
    short stream holds only what it uses, and a stream allocates a handful of
    array sizes however long it runs: MLX keeps freed arrays for reuse by
    size, and a past that grew by a block at a time would leave it one unused
    array of every size it had passed through.
    """
    held = 0 if state.keys is None else state.keys.shape[2]
    if slots <= held:
        return
    rows, heads, _, size = like.shape
    shape = (rows, heads, min(capacity, max(slots, 2 * held, _FIRST_SLOTS)), size)
    keys, values = mx.zeros(shape), mx.zeros(shape)
    if state.end:
        keys[:, :, : state.end] = state.keys[:, :, : state.end]
        values[:, :, : state.end] = state.values[:, :, : state.end]
    state.keys, state.values = keys, values


def _attend_lane(
    state: _AttentionState,
    cache: _AttentionCache,
    query: mx.array,
    key: mx.array,
    value: mx.array,
) -> mx.array:
    """One lane's attention for its new frames [rows, frames, heads, dim]:
    writes the new keys and values, returns [rows, heads, frames, dim].

    The new frames attend over the whole buffer under a mask, so every block
    works on arrays of the same sizes.
    """
    frames = key.shape[1]
    if state.end + frames > cache.capacity:
        _compact(state, cache)
    first = state.end
    cos, sin = cache.tables(first, first + frames)
    key = apply_rope(key.transpose(0, 2, 1, 3), cos, sin)
    _reserve(state, first + frames, cache.capacity, key)
    state.keys[:, :, first : first + frames] = key
    state.values[:, :, first : first + frames] = value.transpose(0, 2, 1, 3)
    state.end = first + frames
    return attention(
        apply_rope(query.transpose(0, 2, 1, 3), cos, sin),
        state.keys,
        state.values,
        cache.mask(frames, first, state.keys.shape[2]),
    )


def _attend(block, features, states, cache):
    """One attention block over the new frames [batch, bands, frames, width].

    ``features`` stacks one batch per lane in ``states``. Only the attention
    itself runs lane by lane; every layer around it runs once for all of them.
    """
    time_block = block.time_transformer
    attn = time_block.attn
    batch, bands, frames, width = features.shape
    rows = features.reshape(batch * bands, frames, width)
    qkv = attn.qkv(time_block.norm1(rows)).reshape(
        batch * bands, frames, 3, attn.num_heads, attn.head_dim
    )
    query, key, value = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    if len(states) == 1:
        output = _attend_lane(states[0], cache, query, key, value)
    else:
        lanes = zip(*(mx.split(t, len(states)) for t in (query, key, value)))
        output = mx.concatenate(
            [_attend_lane(state, cache, *parts) for state, parts in zip(states, lanes)]
        )
    if attn.exclusive:
        output = exclusive(output, value.transpose(0, 2, 1, 3))
    output = output.transpose(0, 2, 1, 3).reshape(batch * bands, frames, width)
    rows = time_block.feed_forward(rows + attn.proj(output))
    return block.across_bands(rows, features.shape)


def _scan(block, features, states):
    """One dual-path Mamba block over the new frames of every lane's batch:
    the time scan carries each lane's state for its own rows."""
    batch, bands, frames, width = features.shape
    rows = features.reshape(batch * bands, frames, width)
    if len(states) == 1:
        carried = states[0].carried
    elif states[0].carried is None:
        carried = None
    else:
        carried = tuple(
            mx.concatenate(parts) for parts in zip(*(s.carried for s in states))
        )
    mamba = block.time_mamba
    forward, carried = mamba.forward_blocks(rows, carried)
    if len(states) == 1:
        states[0].carried = carried
    else:
        lanes = zip(*(mx.split(part, len(states)) for part in carried))
        for state, parts in zip(states, lanes):
            state.carried = parts
    return block.across_bands(rows + mamba.merge(forward, rows), features.shape)


def _state_arrays(lanes: list) -> list:
    """Every array a stream carries to its next block."""
    arrays = []
    for lane in lanes:
        for state in lane or ():
            if isinstance(state, _MambaState):
                arrays.extend(state.carried or ())
            elif state.keys is not None:
                arrays.extend((state.keys, state.values))
    return arrays


class Stream:
    """Runs a model over 48 kHz audio with a session-specific look-ahead.

    ``push`` takes new mono float samples, ``[samples]`` or a batch
    ``[clips, samples]`` of clips streamed in lockstep, and returns the output
    samples that became final as a NumPy array of the rank that was pushed;
    ``flush`` ends the stream and returns the rest. Up to ``block_frames``
    frames are computed together: a frame is computed as soon as its analysis
    window is complete, so the block sets throughput, not latency.
    ``cache_frames`` bounds the time attention's past (by default the
    checkpoint's attention window, else its training chunk). A batch of clips
    padded with silence to one length passes ``lengths``, each clip's own.

    With ``window_frames`` and ``crossfade_frames`` the time attention never
    looks back across a window boundary. Lane A carries the output; lane B
    starts ``crossfade_frames`` before each boundary with lane A's Mamba
    states and an empty attention past. The two decoder outputs blend linearly
    over the crossfade, then lane B becomes lane A. The recurrence is kept
    throughout; only the attention's past is bounded, which keeps a long
    session from drifting.
    """

    def __init__(
        self,
        model,
        block_frames: int = 4,
        cache_frames: int | None = None,
        lengths: list[int] | None = None,
        window_frames: int | None = None,
        crossfade_frames: int | None = None,
        lookahead_frames: int | None = None,
    ) -> None:
        if not model.config.streams:
            raise ValueError(
                "This checkpoint has no streaming mode: load mode='streaming'"
            )
        if block_frames < 1:
            raise ValueError("Process at least one frame per block.")
        config = model.config
        self.model = model
        self.block_frames = block_frames
        self.cache_frames = (
            cache_frames
            or config.attention_window_frames
            or max(
                1, round(config.chunk_seconds * config.sample_rate / config.hop_length)
            )
        )
        if lookahead_frames is None:
            lookahead_frames = (
                model.lookahead_choices[0] if model.offline else model.lookahead_frames
            )
        self._lookahead_index = model._lookahead_position(lookahead_frames)
        self.lookahead = model.lookahead_choices[self._lookahead_index]
        self.n_fft, self.hop = config.n_fft, config.hop_length
        self.sample_rate = config.sample_rate
        self.states = [
            _AttentionState() if isinstance(block, DualPathAttention) else _MambaState()
            for block in model.blocks
        ]
        if (window_frames is None) != (crossfade_frames is None):
            raise ValueError("window_frames and crossfade_frames go together.")
        if window_frames is not None and not (0 < crossfade_frames < window_frames):
            raise ValueError(
                "crossfade_frames must be positive and shorter" " than window_frames."
            )
        self.window_frames, self.crossfade_frames = (window_frames, crossfade_frames)
        self.states_b = None
        self.boundaries = []
        # A windowed lane lasts its window and the crossfade before it; one
        # that never outgrows the cache plus a block needs no compacting.
        lane = None if window_frames is None else window_frames + crossfade_frames
        if lane is not None and lane <= self.cache_frames + block_frames:
            capacity = lane
        else:
            capacity = self.cache_frames + max(self.cache_frames // 2, block_frames)
        self._attention = _AttentionCache(
            self.cache_frames,
            capacity,
            config.width // config.num_heads,
            config.attention_window_frames,
        )
        self._window = np.array(model._window, dtype=np.float32)
        self._rank = None
        self._audio = np.zeros((1, 0), dtype=np.float32)
        self._audio_base = 0
        self._frames = 0
        self._emitted = 0
        self._raw = []
        self._spectra = []
        self._pending_base = 0
        self._ola = np.zeros((1, self.n_fft), dtype=np.float32)
        self._envelope = np.zeros((1, self.n_fft), dtype=np.float32)
        self._ola_base = 0
        self._released = 0
        self._closed = False
        self._limits = (
            None if lengths is None else [int(n) // self.hop + 1 for n in lengths]
        )

    @property
    def latency_samples(self) -> int:
        """Input samples that must follow an output sample before its release.

        The analysis window of the last frame that touches it and the
        look-ahead frames, to within one hop of frame rounding.
        """
        return self.n_fft + self.hop * self.lookahead

    @property
    def latency_seconds(self) -> float:
        """The stream's algorithmic latency in seconds."""
        return self.latency_samples / self.sample_rate

    def _analyze(self, first: int, count: int) -> np.ndarray:
        """Spectra [count, clips, bins] of frames from ``first``, together:
        each frame's window of the audio, zeros where there is none."""
        start = first * self.hop - self.n_fft // 2
        stop = (first + count - 1) * self.hop - self.n_fft // 2 + self.n_fft
        total = self._audio_base + self._audio.shape[1]
        lo, hi = max(start, self._audio_base), min(stop, total)
        if hi > lo:
            audio = self._audio[:, lo - self._audio_base : hi - self._audio_base]
        else:
            lo = hi = start
            audio = self._audio[:, :0]
        if lo > start or hi < stop:
            audio = np.pad(audio, ((0, 0), (lo - start, stop - hi)))
        segments = np.lib.stride_tricks.sliding_window_view(audio, self.n_fft, axis=1)[
            :, :: self.hop
        ]
        return (
            np.fft.rfft(segments * self._window).astype(np.complex64).transpose(1, 0, 2)
        )

    def _run_block(self, spectra: np.ndarray) -> np.ndarray:
        """The backbone and decoder over spectra [frames, batch, bins]."""
        model = self.model
        features = model.encode(
            mx.array(spectra.transpose(1, 2, 0)), self._lookahead_index
        )
        film = model.film(self._lookahead_index)
        if self.window_frames is None:
            raw = model.denoise_decoder(self._backbone(features, [self.states], film))
        else:
            raw = self._windowed(features, film, spectra.shape[0])
        # evaluated with the carried states, or their graphs would grow with
        # the session
        mx.eval(raw, *_state_arrays([self.states, self.states_b]))
        return np.array(raw).transpose(2, 0, 1, 3)

    def _backbone(
        self, features: mx.array, lanes: list, film: mx.array | None
    ) -> mx.array:
        """The blocks over the new frames for each lane's states, the lanes
        stacked into one batch: [lanes * batch, bands, frames, width]."""
        if len(lanes) > 1:
            features = mx.concatenate([features] * len(lanes))
        for index, block in enumerate(self.model.blocks):
            states = [lane[index] for lane in lanes]
            if isinstance(block, DualPathAttention):
                features = _attend(block, features, states, self._attention)
            else:
                features = _scan(block, features, states)
            if film is not None:
                features = features * (1 + film[index, 0]) + film[index, 1]
        return features

    def _next_cut(self) -> int:
        """The first frame after the current one that a block may not cross
        into: the next crossfade start or window boundary (none without
        windows)."""
        if self.window_frames is None:
            return self._frames + self.block_frames
        start = self._frames - self._frames % self.window_frames
        crossfade_start = start + self.window_frames - self.crossfade_frames
        if self._frames < crossfade_start:
            return crossfade_start
        return start + self.window_frames

    def _windowed(
        self, features: mx.array, film: mx.array | None, frames: int
    ) -> mx.array:
        """Two lanes across a window boundary: lane B starts at the
        crossfade's first frame with the Mamba states of lane A and the
        attention empty, the decoder outputs blend linearly over the
        crossfade, and lane B carries on from the boundary. Blocks never
        cross a crossfade start or a boundary (``_next_cut``)."""
        first = self._frames % self.window_frames
        crossfade_start = self.window_frames - self.crossfade_frames
        if first + frames > self.window_frames or (
            first < crossfade_start < first + frames
        ):
            raise RuntimeError(
                "a block crossed a crossfade start or a window" " boundary"
            )
        decoder = self.model.denoise_decoder
        if first >= crossfade_start and self.states_b is None:
            # taken before lane A consumes this block: lane B starts from the
            # frame before the crossfade
            self.states_b = _clone_states(self.states)
        if first < crossfade_start:
            return decoder(self._backbone(features, [self.states], film))
        # both lanes in one pass: the same features, each lane's own states
        raw, raw_b = mx.split(
            decoder(self._backbone(features, [self.states, self.states_b], film)), 2
        )
        offsets = np.arange(first, first + frames, dtype=np.float32)
        weight = mx.array(
            np.clip((offsets - crossfade_start + 1) / self.crossfade_frames, 0.0, 1.0)
            .astype(np.float32)
            .reshape(1, 1, -1, 1)
        )
        raw = raw * (1 - weight) + raw_b * weight
        if first + frames == self.window_frames:
            self.boundaries.append(self._frames + frames)
            self.states, self.states_b = self.states_b, None
        return raw

    def _frames_of(self, raw: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
        """Windowed synthesis frames of the decoder's output for spectra."""
        delta = np.array(self.model.correction(mx.array(raw), mx.array(spectrum)))
        return (np.fft.irfft(delta, n=self.n_fft) * self._window).astype(np.float32)

    def _grow(self, needed: int) -> None:
        grow = needed - self._ola.shape[1]
        if grow > 0:
            self._ola = np.pad(self._ola, ((0, 0), (0, grow)))
            self._envelope = np.pad(self._envelope, ((0, 0), (0, grow)))

    def _synthesize(self) -> None:
        """Synthesizes the next frame from the decoder's output read
        ``lookahead`` frames later; the last computed frame serves every frame
        beyond it, and a clip's own last frame once the clip has ended."""
        index = self._emitted
        rows = []
        for clip in range(self._audio.shape[0]):
            last = (
                self._frames
                if self._limits is None
                else min(self._frames, self._limits[clip])
            ) - 1
            source = min(index + self.lookahead, last) if index <= last else index
            rows.append(self._raw[source - self._pending_base][clip])
        frame = self._frames_of(
            np.stack(rows), self._spectra[index - self._pending_base]
        )
        active = np.ones((self._audio.shape[0], 1), dtype=np.float32)
        if self._limits is not None:
            active = np.array(
                [[float(index < limit)] for limit in self._limits], dtype=np.float32
            )
        start = index * self.hop - self._ola_base
        needed = start + self.n_fft
        self._grow(needed)
        self._ola[:, start:needed] += frame * active
        self._envelope[:, start:needed] += self._window**2 * active
        self._emitted += 1

    def _advance(self, limit: int) -> None:
        """Computes every frame below ``limit`` in blocks, then synthesizes."""
        while self._frames < limit:
            count = min(
                self.block_frames, limit - self._frames, self._next_cut() - self._frames
            )
            spectra = self._analyze(self._frames, count)
            raw = self._run_block(spectra)
            self._raw.extend(raw)
            self._spectra.extend(spectra)
            self._frames += count
        if self._limits is None:
            self._synthesize_ready()
        while self._emitted + self.lookahead < self._frames:
            self._synthesize()
        self._trim()

    def _synthesize_ready(self) -> None:
        """Synthesizes, together, every frame whose look-ahead frame has been
        computed, as ``_synthesize`` would one by one: the correction and the
        inverse transforms run once, the overlap-add frame by frame in order.
        """
        count = self._frames - self.lookahead - self._emitted
        if count <= 0:
            return
        first = self._emitted - self._pending_base
        frames = self._frames_of(
            np.stack(
                self._raw[first + self.lookahead : first + self.lookahead + count]
            ),
            np.stack(self._spectra[first : first + count]),
        )
        start = self._emitted * self.hop - self._ola_base
        self._grow(start + (count - 1) * self.hop + self.n_fft)
        squared = self._window**2
        for k in range(count):
            at = start + k * self.hop
            self._ola[:, at : at + self.n_fft] += frames[k]
            self._envelope[:, at : at + self.n_fft] += squared
        self._emitted += count

    def _trim(self) -> None:
        """Drops what no frame still needs."""
        drop = self._emitted - self._pending_base
        self._raw, self._spectra = self._raw[drop:], self._spectra[drop:]
        self._pending_base = self._emitted
        keep_from = self._released - self._ola_base
        if keep_from > 0:
            self._ola = self._ola[:, keep_from:]
            self._envelope = self._envelope[:, keep_from:]
            self._ola_base = self._released
        needed_from = min(
            self._released, max(0, self._frames * self.hop - self.n_fft // 2)
        )
        drop_audio = needed_from - self._audio_base
        if drop_audio > 0:
            self._audio = self._audio[:, drop_audio:]
            self._audio_base = needed_from

    def _release(self, upto: int) -> np.ndarray:
        """Output samples [released, upto): input plus synthesized change."""
        total = self._audio_base + self._audio.shape[1]
        start, stop = self._released, min(upto, total)
        if stop <= start:
            return np.zeros((self._audio.shape[0], 0), dtype=np.float32)
        offset = self.n_fft // 2 - self._ola_base
        envelope = self._envelope[:, start + offset : stop + offset]
        delta = self._ola[:, start + offset : stop + offset] / np.maximum(
            envelope, 1e-11
        )
        self._released = stop
        return (
            self._audio[:, start - self._audio_base : stop - self._audio_base] + delta
        )

    def _accept(self, audio) -> np.ndarray:
        samples = np.asarray(audio)
        if samples.ndim not in (1, 2) or samples.dtype.kind != "f":
            raise ValueError(
                "Push mono float samples [samples] or a batch [clips, samples]."
            )
        rank = samples.ndim
        if self._rank is None:
            self._rank = rank
            clips = samples.shape[0] if rank == 2 else 1
            if self._limits is not None and len(self._limits) != clips:
                raise ValueError("lengths names every clip of the batch.")
            if rank == 2:
                self._audio = np.zeros((clips, 0), dtype=np.float32)
                self._ola = np.zeros((clips, self.n_fft), dtype=np.float32)
                self._envelope = np.zeros((clips, self.n_fft), dtype=np.float32)
        if rank != self._rank or (
            rank == 2 and samples.shape[0] != self._audio.shape[0]
        ):
            raise ValueError("Every push of a session has the same rank and batch.")
        samples = samples.astype(np.float32)
        return samples if rank == 2 else samples[None]

    def _deliver(self, released: np.ndarray) -> np.ndarray:
        return released if self._rank == 2 else released[0]

    def push(self, audio) -> np.ndarray:
        """Feeds new samples; returns the output samples that became final."""
        if self._closed:
            raise RuntimeError("The stream was flushed.")
        samples = self._accept(audio)  # the first push sizes the buffers
        self._audio = np.concatenate((self._audio, samples), axis=1)
        total = self._audio_base + self._audio.shape[1]
        computable = (total - self.n_fft // 2) // self.hop + 1
        self._advance(max(0, computable))
        released = self._release(self._emitted * self.hop - self.n_fft // 2)
        self._trim()
        return self._deliver(released)

    def flush(self) -> np.ndarray:
        """Ends the stream and returns every remaining output sample."""
        if self._closed:
            return self._deliver(np.zeros((self._audio.shape[0], 0), dtype=np.float32))
        self._closed = True
        total = self._audio_base + self._audio.shape[1]
        self._advance(total // self.hop + 1)
        while self._emitted < self._frames:
            self._synthesize()
        return self._deliver(self._release(total))
