# Copyright © 2026 Neywa Labs Inc.
# Adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0).

"""ACE Music's looped Qwen3.5 language model.

The pipeline loads and quantizes the physical layers before expanding the layer list
to one entry per logical visit. MLX-Audio's generation loop creates a separate cache for
every entry, while recurrent visits share the same layer weights.

Layout for depth 2: layers 0-7, the shared core 8-15 twice, then 16-23 (32 visits). The
repeated visits are the same layer objects: the weights exist once in memory. Do not save
a model expanded this way, the parameter tree lists the shared layers once per visit.

Loop boundary, applied in front of the first core layer of every visit:

    first visit:   write = P(hidden) * scale;  hidden = initial_state[position] * decay + write
    later visits:  hidden = hidden * decay + write

The first boundary needs the absolute token position. The first full-attention layer is
wrapped to note its cache offset (one integer, or one per row in a batched forward)
before it runs; that is the position of the first token of the current call.

Output head. ``Model.set_head`` restricts what the tied output head scores:
``allow`` (a list of token ids) scores only those rows of the embedding table and
returns minus infinity elsewhere, which also skips reading the rest of the table;
``block`` (an inclusive id range) scores everything and masks that range.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_audio.lm.models.qwen3_5 import Model as _Qwen35
from mlx_audio.lm.models.qwen3_5 import ModelArgs as _ModelArgs

from .config import LoopConfig


@dataclass
class ModelArgs(_ModelArgs):
    """MLX-Audio's Qwen3.5 arguments plus the checkpoint directory, which holds ``loop/``."""

    checkpoint: str = ""
    loop_depth: int | None = None


CONTEXT = 24576


class _Loop:
    """Loop constants plus the two values one forward hands from layer to layer."""

    def __init__(self, width, directory):
        self.ortho_eps = LoopConfig.load(directory).ortho_eps
        weights = mx.load(str(directory / "weights.safetensors"))
        self.projection = weights["projection.weight"].astype(mx.bfloat16)
        step = nn.softplus(weights["dt_bias"].astype(mx.float32))
        self.scale = step.astype(mx.bfloat16)
        self.decay = mx.exp(-step * mx.exp(weights["log_a"].astype(mx.float32))).astype(
            mx.bfloat16
        )
        table = directory / "initial_state.safetensors"
        if table.is_file():
            self.initial = mx.load(str(table))["initial_state"]
        else:
            self.initial = mx.random.normal(
                (CONTEXT, width), dtype=mx.bfloat16, key=mx.random.key(42)
            )
            self.initial = self.initial / math.sqrt(width)
        self.start = 0  # position of the first token of the current call
        self.write = None  # the first visit's write vector
        mx.eval(self.projection, self.scale, self.decay, self.initial)


class _Wrapped(nn.Module):
    """A layer with something done in front of it; every other attribute is the layer's."""

    def __init__(self, layer, loop):
        super().__init__()
        self.layer = layer
        self._loop = loop

    def __getattr__(self, key):
        if key in self:
            return self[key]
        if key == "layer":
            raise AttributeError(key)
        return getattr(self["layer"], key)


class PositionTap(_Wrapped):
    """A full-attention layer that records where the current call starts."""

    def __call__(self, hidden, mask=None, cache=None):
        self._loop.start = 0 if cache is None else cache.offset
        return self.layer(hidden, mask=mask, cache=cache)


class Boundary(_Wrapped):
    """A core-entry layer preceded by the loop boundary."""

    def __init__(self, layer, loop, first):
        super().__init__(layer, loop)
        self._first = first

    def __call__(self, hidden, mask=None, cache=None):
        loop = self._loop
        if self._first:
            loop.write = (hidden @ loop.projection.T) * loop.scale
            length, start = hidden.shape[1], loop.start
            if isinstance(start, mx.array):  # batched forward: one start per row
                state = loop.initial[start[:, None] + mx.arange(length)[None]]
            else:
                state = loop.initial[start : start + length]
        else:
            state = hidden
        retained = state * loop.decay
        if loop.ortho_eps is not None:
            value, anchor = retained.astype(mx.float32), loop.write.astype(mx.float32)
            coefficient = (value * anchor).sum(axis=-1, keepdims=True) / (
                (anchor * anchor).sum(axis=-1, keepdims=True) + loop.ortho_eps
            )
            retained = (value - coefficient * anchor).astype(retained.dtype)
        return self.layer(retained + loop.write, mask=mask, cache=cache)


class Head(nn.Module):
    """The tied embedding table with an optionally restricted output projection."""

    def __init__(self, table):
        super().__init__()
        self.table = table
        self._rows = self._mask = self._scored = None

    @property
    def scored(self):
        """The last output on the allowed rows only, ``[..., len(allow)]`` in sorted id order.

        The sampled round reads this to work on the stage vocabulary; the full-width
        logits ``as_linear`` returns are then never evaluated.
        """
        return self._scored

    def __getattr__(self, key):
        if key in self:
            return self[key]
        if key == "table":
            raise AttributeError(key)
        return getattr(self["table"], key)

    def __call__(self, ids):
        return self.table(ids)

    def restrict(self, allow=None, block=None):
        table, size = self.table, self.table.weight.shape[0]
        self._rows = self._mask = self._scored = None
        if allow is not None:
            ids = mx.array(sorted(allow))
            # A quantized table keeps its scales and biases per row, so rows gather cleanly.
            parts = [table.weight[ids]] + (
                [table.scales[ids], table.biases[ids]] if "scales" in table else []
            )
            mx.eval(parts)
            self._rows = (ids, parts, size)
        elif block is not None:
            mask = mx.zeros((size,), dtype=mx.float32)
            mask[block[0] : block[1] + 1] = -mx.inf
            self._mask = mask

    def as_linear(self, hidden):
        if self._rows is None:
            logits = self.table.as_linear(hidden)
            return (
                logits
                if self._mask is None
                else logits + self._mask.astype(logits.dtype)
            )
        ids, parts, size = self._rows
        if len(parts) == 1:
            scored = hidden @ parts[0].T
        else:
            scored = mx.quantized_matmul(
                hidden,
                parts[0],
                scales=parts[1],
                biases=parts[2],
                transpose=True,
                group_size=self.table.group_size,
                bits=self.table.bits,
                mode=self.table.mode,
            )
        self._scored = scored
        logits = mx.full((*hidden.shape[:-1], size), -mx.inf, dtype=scored.dtype)
        logits[..., ids] = scored
        return logits


class Model(_Qwen35):
    def _expand(self):
        """Replace the 24 physical layers by the logical visit list and wrap the output head."""
        if getattr(self, "_expanded", False):
            raise RuntimeError("The loop has already been expanded")
        tower = self.language_model.model
        physical = list(tower.layers)
        directory = Path(self.args.checkpoint) / "loop"
        config = LoopConfig.load(directory, depth=self.args.loop_depth)
        if len(physical) != sum(config.layout):
            raise ValueError("Loop layout does not match the physical layer count")
        core = range(config.layout[0], sum(config.layout[:2]))
        depth = config.depth
        loop = _Loop(self.language_model.args.hidden_size, directory)
        tap = next(i for i in range(core.start) if not physical[i].is_linear)
        logical = physical[: core.start]
        logical[tap] = PositionTap(physical[tap], loop)
        for visit in range(depth):
            logical.append(Boundary(physical[core.start], loop, first=visit == 0))
            logical.extend(physical[core.start + 1 : core.stop])
        logical.extend(physical[core.stop :])
        tower.layers = logical
        tower.embed_tokens = Head(tower.embed_tokens)
        self._expanded = True

    def set_head(self, allow=None, block=None):
        """Restrict the output head; no arguments restores the full vocabulary."""
        self.language_model.model.embed_tokens.restrict(allow, block)
