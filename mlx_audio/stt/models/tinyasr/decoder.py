"""TinyASR prediction network and transducer decoding."""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.context = config.context
        self.embedding = nn.Embedding(len(config.tokens), 512)
        kernel = config.context - max(0, config.conv2 - 1)
        self.conv = nn.Conv1d(512, 512, kernel, groups=128, bias=False)
        if config.conv2:
            self.conv2_dw = nn.Conv1d(512, 512, config.conv2, groups=512)
            self.conv2_in = nn.Linear(512, 512)
            self.conv2_out = nn.Linear(256, 512, bias=False)
            self.conv2_gate = mx.zeros((1,))
        if config.lstm:
            self.lstm = nn.LSTM(512, 512)
            self.lstm_proj = nn.Linear(512, 512, bias=False)
            self.lstm_gate = mx.array(0.0)

    def __call__(self, context, state=None):
        emb = self.embedding(context)
        h = nn.relu(self.conv(emb))
        y = h[:, -1]
        if "conv2_dw" in self:
            vg = self.conv2_in(self.conv2_dw(h)[:, 0])
            v, g = mx.split(vg, 2, axis=-1)
            y = y + self.conv2_gate * self.conv2_out(v * nn.silu(g))
        if "lstm" in self:
            # The initial state consumes one blank, then only emitted labels.
            h, c = self.lstm(emb[:, -1:], *(state or ()))
            state = h[:, 0], c[:, 0]
            y = y + self.lstm_gate * self.lstm_proj(state[0])
        return y, state


class Joiner(nn.Module):
    def __init__(self, config):
        super().__init__()
        encoder_dim = (
            config.stacks[0].dim * config.output_factor
            if config.zapformer
            else max(s.dim for s in config.stacks)
        )
        self.encoder_proj = nn.Linear(encoder_dim, 512)
        self.decoder_proj = nn.Linear(512, 512)
        self.output_linear = nn.Linear(512, len(config.tokens))
        self.duration_linear = (
            nn.Linear(512, config.durations) if config.durations else None
        )

    def __call__(self, encoded, prediction, ids):
        h = mx.tanh(encoded + prediction)
        logits = self.output_linear(h)[:, ids]
        durations = (
            self.duration_linear(h) if self.duration_linear is not None else None
        )
        return logits, durations


class GreedyDecoder:
    """Prediction state for one utterance, independent of acoustic chunk boundaries."""

    def __init__(self, model, lang):
        self.decoder = model.decoder
        self.joiner = model.joiner
        self.ids = mx.array(model.config.token_ids(lang))
        self.language_vector = model.language_vector(lang)
        self.context = [0] * self.decoder.context
        self.state = self.prediction = None
        self.frame = self.run = 0

    def steps(self, encoded):
        """Yield a (token, frame) pair per decision, including blanks."""
        encoded = self.joiner.encoder_proj(encoded)
        while self.frame < encoded.shape[0]:
            if self.prediction is None:
                y, self.state = self.decoder(mx.array([self.context]), self.state)
                self.prediction = self.joiner.decoder_proj(y + self.language_vector)
            # Until the next emission the decoder is constant. Score several
            # frames together so blank runs need only one device synchronization.
            start = self.frame
            logits, durations = self.joiner(
                encoded[start : start + 8], self.prediction, self.ids
            )
            best = self.ids[mx.argmax(logits, axis=-1)]
            if durations is not None:
                skip = mx.where(
                    best == 0,
                    mx.argmax(durations[:, 1:], axis=-1) + 1,
                    mx.argmax(durations, axis=-1),
                )
            else:
                skip = (best == 0).astype(mx.uint32)
            choices = mx.stack([best, skip], axis=1).tolist()
            while self.frame - start < len(choices):
                frame = self.frame
                token, step = choices[frame - start]
                if token:
                    self.context = self.context[1:] + [token]
                    self.prediction = None
                self.run = self.run + 1 if step == 0 else 0
                if self.run >= (5 if durations is not None else 3):
                    step, self.run = 1, 0
                self.frame += step
                yield token, frame
                if token:
                    break
        # A TDT duration can jump past the last frame of this chunk.
        self.frame -= encoded.shape[0]


@dataclass
class _Hypothesis:
    tokens: tuple = ()
    frames: tuple = ()
    score: float = 0.0
    state: tuple | None = None
    prediction: mx.array | None = None


def _merge(bucket, hyp):
    # Combine paths spelling the same prefix, retaining the first alignment.
    if hyp.tokens in bucket:
        other = bucket[hyp.tokens]
        hi, lo = sorted((other.score, hyp.score), reverse=True)
        other.score = hi + math.log1p(math.exp(lo - hi))
    else:
        bucket[hyp.tokens] = hyp


def _predict(hyps, decoder, joiner, language_vector):
    pending = [h for h in hyps if h.prediction is None]
    if pending:
        blank = (0,) * decoder.context
        contexts = [(blank + h.tokens)[-decoder.context :] for h in pending]
        state = None
        if pending[0].state is not None:
            state = tuple(mx.concatenate(xs) for xs in zip(*(h.state for h in pending)))
        y, state = decoder(mx.array(contexts), state)
        predictions = joiner.decoder_proj(y + language_vector)
        for i, h in enumerate(pending):
            h.prediction = predictions[i : i + 1]
            if state is not None:
                h.state = tuple(x[i : i + 1] for x in state)
    return mx.concatenate([h.prediction for h in hyps])


def _candidates(logits, durations, ids, beam):
    # Only the top beam tokens per hypothesis can survive, regardless of
    # duration. Move just those scores and the small duration head to Python.
    scores = nn.log_softmax(logits, axis=-1)
    count = min(beam, scores.shape[-1])
    indices = mx.argpartition(-scores, kth=count - 1, axis=-1)[:, :count]
    tokens = ids[indices]
    scores = mx.take_along_axis(scores, indices, axis=-1)
    if durations is None:
        mx.eval(tokens, scores)
        for row, values in zip(tokens.tolist(), scores.tolist()):
            yield [(v, token, 1) for v, token in zip(values, row)]
    else:
        durations = nn.log_softmax(durations, axis=-1)
        mx.eval(tokens, scores, durations)
        for row, values, skips in zip(
            tokens.tolist(), scores.tolist(), durations.tolist()
        ):
            pairs = [
                (v + s, token, d)
                for v, token in zip(values, row)
                for d, s in enumerate(skips)
                if token or d
            ]
            yield sorted(pairs, reverse=True)[:beam]


def beam_search(decoder, joiner, encoded, ids, language_vector, max_tokens, beam):
    """Modified RNN-T beam search or joint token-duration search (TDT)."""
    end = encoded.shape[0]
    buckets = [{} for _ in range(end + 1)]
    buckets[0][()] = _Hypothesis()
    for frame in range(end):
        current, buckets[frame] = buckets[frame], {}
        # Duration zero reuses the frame, with a bounded number of expansions.
        for turn in range(6):
            if not current:
                break
            hyps = sorted(current.values(), key=lambda h: h.score, reverse=True)[:beam]
            pred = _predict(hyps, decoder, joiner, language_vector)
            logits, durations = joiner(encoded[frame], pred, ids)
            candidates = _candidates(logits, durations, ids, beam)
            paths = [
                (hyps[i].score + score, i, token, step)
                for i, row in enumerate(candidates)
                for score, token, step in row
            ]
            if durations is None:
                # RNN-T prunes across all hypotheses before merging.
                paths = sorted(paths, reverse=True)[:beam]
            current = {}
            for score, i, token, step in paths:
                h = hyps[i]
                if token:
                    child = _Hypothesis(
                        h.tokens + (token,), h.frames + (frame,), score, h.state
                    )
                else:
                    child = _Hypothesis(
                        h.tokens, h.frames, score, h.state, h.prediction
                    )
                if turn == 5:
                    step = max(1, step)
                target = min(end, frame + step)
                if len(child.tokens) >= max_tokens:
                    target = end
                _merge(current if target == frame else buckets[target], child)
    best = max(buckets[end].values(), key=lambda h: h.score)
    return list(zip(best.tokens, best.frames))
