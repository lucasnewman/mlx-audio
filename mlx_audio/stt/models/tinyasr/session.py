"""Append-only live inference with TinyASR's greedy first pass."""

from collections import deque

import mlx.core as mx

from .decoder import GreedyDecoder
from .encoder import features


class StreamingSession:
    input_sample_rate = 16000

    def __init__(self, model, lang):
        self.model = model
        self.lang = lang
        self.decoder = GreedyDecoder(model, lang)
        self._queue = deque()
        self._closed = self._draining = self.done = False
        self._pcm = mx.zeros((0,))
        self._offset = 0
        self._started = False
        self._heard_audio = False
        self._steps = iter(())
        self._window = 2 * model.config.chunk + 13
        self._cache = {}
        self._layers = [[{} for _ in range(s.layers)] for s in model.config.stacks]
        self._history = None

    def feed(self, samples):
        if self._closed or self.done:
            raise RuntimeError("Cannot feed a closed TinyASR session")
        if samples.ndim != 1:
            raise ValueError("Expected mono PCM")
        if samples.size:
            self._queue.append(samples)

    def close(self):
        if not self._closed:
            self._closed = True
            self._queue.append(None)

    def _next_features(self):
        # Frame i reads [160*i - 120, 160*i + 280). Keep one preceding
        # frame so only the very first window reflects the start of the audio.
        required = (self._window + self._offset) * 160 + 120
        while self._pcm.size < required:
            if self._draining:
                self.done = True
                return None
            if not self._queue:
                return None
            part = self._queue.popleft()
            if part is None:
                self._draining = True
                # Flush the final words and include the end-reflected frames.
                part = mx.zeros(
                    (max(self.input_sample_rate, self._window * 160) + 200,)
                )
            else:
                part = mx.array(part, dtype=mx.float32)
            self._pcm = mx.concatenate([self._pcm, part])
        if not self._heard_audio:
            self._heard_audio = bool(mx.any(self._pcm[:required]))
        window = features(self._pcm[:required])[
            self._offset : self._offset + self._window
        ]
        advance = 2 * self.model.config.chunk + self._offset - 1
        self._pcm = self._pcm[advance * 160 :]
        self._offset = 1
        return window

    def _encode(self, window):
        model = self.model
        cfg = model.config
        lang = model.lang_embed(mx.array([self.lang]))
        if cfg.zapformer:
            # Zapformer uses a sliding window and chunk-masked attention.
            if self._history is None:
                self._history = window
            else:
                limit = 2 * (cfg.left_context + cfg.chunk) + 16
                self._history = mx.concatenate(
                    [self._history, window[-2 * cfg.chunk :]]
                )[-limit:]
            x = model.encoder_embed(self._history) + lang
            x = model.encoder(x, cfg.chunk, cfg.left_context)
            return x[-(cfg.chunk // cfg.output_factor) :]

        x = model.encoder_embed(window, self._cache) + lang
        x = model.encoder(x, self._layers)
        mx.async_eval(x, self._layers, self._cache)
        return x

    def step(self, *, max_decode_tokens=4):
        if max_decode_tokens < 1:
            raise ValueError("max_decode_tokens must be positive")
        deltas = []
        while max_decode_tokens and not self.done:
            decision = next(self._steps, None)
            if decision is None:
                window = self._next_features()
                if window is None:
                    break
                if not self._heard_audio:
                    continue
                self._steps = self.decoder.steps(self._encode(window))
                continue
            max_decode_tokens -= 1
            token, _ = decision
            piece = self.model.config.piece(token, self.lang).replace("▁", " ")
            if not self._started:
                piece = piece.lstrip()
            if piece:
                deltas.append(piece)
                self._started = True
        return deltas

    def transcribe(self, audio, max_tokens):
        self.feed(audio)
        self.close()
        while not self.done:
            for delta in self.step(max_decode_tokens=32):
                yield delta
                max_tokens -= 1
                if not max_tokens:
                    return
