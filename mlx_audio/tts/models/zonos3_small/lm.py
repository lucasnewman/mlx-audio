# Adapted from Zyphra's ZONOS3-Small inference engine (Apache-2.0):
# https://github.com/Zyphra/ZONOS3-Small
"""ZONOS3-Small language model: Gated DeltaNet + global attention, latent MoE, block attention residuals.

Sequences are unbatched ``[rows, dim]``. Matrices run in their stored dtype
(bfloat16); norms, residual mixing, recurrent states, routing and the experts run
in float32, as in the reference engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
from mlx import nn

from ..zonos3.gdn_kernel import gated_delta
from .config import LMConfig

_KV_BLOCK = 256
_CONV_TAPS = 4
# From this many (row, expert) routes on, routes are sorted by expert so that
# each expert's weights are read once per call.
_SORT_ROUTES = 64


@dataclass
class LMState:
    """Decoding state of one sequence."""

    position: int = 0
    kv: dict[int, tuple[mx.array, mx.array]] = field(default_factory=dict)
    gdn: dict[int, mx.array] = field(default_factory=dict)
    conv: dict[int, mx.array] = field(default_factory=dict)

    def arrays(self) -> list[mx.array]:
        out = [a for pair in self.kv.values() for a in pair]
        return out + list(self.gdn.values()) + list(self.conv.values())


def _rms(x: mx.array, weight: mx.array | None, eps: float) -> mx.array:
    return mx.fast.rms_norm(x.astype(mx.float32), weight, eps)


class ExpertMatrix(nn.Module):
    """A stack of expert matrices ``[experts, rows, cols]`` in one of three formats.

    * ``nvfp4``: e2m1 codes, one e4m3 scale per 16 columns and one float32 scale
      per expert. These are the released calibrated codes, not a requantization.
    * ``q8``: int8 with one scale per row, held as MLX affine groups of 128.
    * ``bf16``: dense.
    """

    def __init__(self, experts: int, rows: int, cols: int, fmt: str):
        super().__init__()
        self.fmt = fmt
        if fmt == "nvfp4":
            self.weight = mx.zeros((experts, rows, cols // 8), mx.uint32)
            self.scales = mx.zeros((experts, rows, cols // 16), mx.uint8)
            self.global_scale = mx.zeros((experts,), mx.float32)
        elif fmt == "q8":
            self.weight = mx.zeros((experts, rows, cols // 4), mx.uint32)
            self.scales = mx.zeros((experts, rows, cols // 128), mx.float32)
            self.biases = mx.zeros((experts, rows, cols // 128), mx.float32)
        elif fmt == "bf16":
            self.weight = mx.zeros((experts, rows, cols), mx.bfloat16)
        else:
            raise ValueError(f"unknown expert format {fmt!r}")

    def __call__(self, x: mx.array, ids: mx.array, sorted_ids: bool) -> mx.array:
        """x ``[routes, 1, cols]`` float32, ids ``[routes]`` -> ``[routes, 1, rows]``."""
        kw = dict(rhs_indices=ids, sorted_indices=sorted_ids)
        if self.fmt == "nvfp4":
            y = mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                transpose=True,
                group_size=16,
                bits=4,
                mode="nvfp4",
                **kw,
            )
            return y * self.global_scale[ids][:, None, None]
        if self.fmt == "q8":
            return mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=128,
                bits=8,
                **kw,
            )
        weight = self.weight.swapaxes(-1, -2)
        return mx.gather_mm(x.astype(weight.dtype), weight, **kw).astype(mx.float32)


class GatedDeltaNet(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.c = c
        width = c.gdn_conv_dim + c.gdn_value_dim + 2 * c.gdn_v_heads
        # q | k | v | z | a | b
        self.in_proj = nn.Linear(c.dim, width, bias=False)
        self.out_proj = nn.Linear(c.gdn_value_dim, c.dim, bias=False)
        self.conv = mx.zeros((c.gdn_conv_dim, _CONV_TAPS))
        self.A_log = mx.zeros((c.gdn_v_heads,))
        self.dt_bias = mx.zeros((c.gdn_v_heads,))
        self.norm = mx.ones((c.gdn_head_dim,))

    def __call__(self, x: mx.array, layer: int, state: LMState) -> mx.array:
        c, n = self.c, x.shape[0]
        hd, hv, hk = c.gdn_head_dim, c.gdn_v_heads, c.gdn_qk_heads
        qk, cd, vd = c.gdn_inner_dim, c.gdn_conv_dim, c.gdn_value_dim
        mixed = self.in_proj(x)
        history = state.conv.get(layer)
        if history is None:
            history = mx.zeros((_CONV_TAPS - 1, cd), mixed.dtype)
        rows = mx.concatenate([history, mixed[:, :cd]])
        state.conv[layer] = rows[-(_CONV_TAPS - 1) :]
        rows = rows.astype(mx.float32)
        conv = rows[:n] * self.conv[:, 0]
        for tap in range(1, _CONV_TAPS):
            conv = conv + rows[tap : tap + n] * self.conv[:, tap]
        conv = nn.silu(conv)
        q = conv[:, :qk].reshape(n, hk, hd)
        k = conv[:, qk : 2 * qk].reshape(n, hk, hd)
        v = conv[:, 2 * qk :].reshape(n, hv, hd)
        q = q * mx.rsqrt(mx.square(q).sum(-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt(mx.square(k).sum(-1, keepdims=True) + 1e-6)
        ab = mixed[:, cd + vd :].astype(mx.float32)
        decay = mx.exp(-mx.exp(self.A_log) * nn.softplus(ab[:, :hv] + self.dt_bias))
        beta = mx.sigmoid(ab[:, hv:])
        s0 = state.gdn.get(layer)
        if s0 is None:
            s0 = mx.zeros((hv, hd, hd), mx.float32)
        y, s1 = gated_delta(
            (q * hd**-0.5)[None], k[None], v[None], decay[None], beta[None], s0[None]
        )
        state.gdn[layer] = s1[0]
        z = mixed[:, cd : cd + vd].astype(mx.float32).reshape(n, hv, hd)
        out = _rms(y[0], self.norm, 1e-5) * nn.silu(z)
        return self.out_proj(out.reshape(n, vd).astype(x.dtype))


class GlobalAttention(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.c = c
        width = (c.n_heads + 2 * c.n_kv_heads) * c.head_dim + c.n_heads
        # q | k | v | head gate
        self.in_proj = nn.Linear(c.dim, width, bias=False)
        self.out_proj = nn.Linear(c.n_heads * c.head_dim, c.dim, bias=False)
        self.temperature = mx.ones((c.n_heads,))

    def __call__(self, x: mx.array, layer: int, state: LMState) -> mx.array:
        c, n = self.c, x.shape[0]
        h, hkv, hd = c.n_heads, c.n_kv_heads, c.head_dim
        lo, hi = state.position, state.position + n
        raw = self.in_proj(x)
        q = raw[:, : h * hd].reshape(n, h, hd)
        k = raw[:, h * hd : (h + hkv) * hd].reshape(n, hkv, hd)
        v = raw[:, (h + hkv) * hd : (h + 2 * hkv) * hd].reshape(n, hkv, hd)
        gate = mx.sigmoid(raw[:, (h + 2 * hkv) * hd :].astype(mx.float32))
        q = _rms(q, None, 1e-6) * self.temperature[:, None]
        k = _rms(k, None, 1e-6)
        q, k = (
            mx.fast.rope(
                t.swapaxes(0, 1)[None],
                hd,
                traditional=True,
                base=c.rope_theta,
                scale=1.0,
                offset=lo,
            ).astype(x.dtype)
            for t in (q, k)
        )
        v = v.swapaxes(0, 1)[None]
        keys, values = state.kv.get(layer, (None, None))
        have = 0 if keys is None else keys.shape[2]
        if have < hi:
            capacity = -(-hi // _KV_BLOCK) * _KV_BLOCK
            pad = mx.zeros((1, hkv, capacity - have, hd), x.dtype)
            # keys and values are written in place, so they must be separate arrays
            keys, values = (
                mx.concatenate([pad[:, :, :0] if t is None else t, pad], axis=2)
                for t in (keys, values)
            )
        keys[:, :, lo:hi] = k
        values[:, :, lo:hi] = v
        state.kv[layer] = (keys, values)
        mask = None
        if n > 1:
            mask = mx.arange(hi)[None] <= mx.arange(lo, hi)[:, None]
        out = mx.fast.scaled_dot_product_attention(
            q, keys[:, :, :hi], values[:, :, :hi], scale=hd**-0.5, mask=mask
        )[0].swapaxes(0, 1)
        out = (out * gate[..., None]).astype(x.dtype)
        return self.out_proj(out.reshape(n, h * hd))


class DenseFFN(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        # rows alternate up, gate
        self.in_proj = nn.Linear(c.dim, 2 * c.ffn_hidden, bias=False)
        self.out_proj = nn.Linear(c.ffn_hidden, c.dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.in_proj(x)
        return self.out_proj(h[:, 0::2] * nn.silu(h[:, 1::2]))


class LatentMoE(nn.Module):
    def __init__(self, c: LMConfig, fmt: str):
        super().__init__()
        self.c = c
        # latent projection | router (its input norm's gain is folded in)
        self.in_proj = nn.Linear(c.dim, c.routed_dim + c.moe_n_experts, bias=False)
        self.out_proj = nn.Linear(c.routed_dim, c.dim, bias=False)
        self.router_bias = mx.zeros((c.moe_n_experts,))
        # rows alternate up, gate
        self.experts_in = ExpertMatrix(
            c.moe_n_experts, 2 * c.expert_hidden, c.routed_dim, fmt
        )
        self.experts_out = ExpertMatrix(
            c.moe_n_experts, c.routed_dim, c.expert_hidden, fmt
        )

    def __call__(self, x: mx.array) -> mx.array:
        c, n, topk = self.c, x.shape[0], self.c.moe_router_topk
        raw = self.in_proj(x).astype(mx.float32)
        rstd = mx.rsqrt(
            mx.square(x.astype(mx.float32)).mean(-1, keepdims=True) + c.norm_eps
        )
        logits = raw[:, c.routed_dim :] * rstd
        ids = mx.argpartition(self.router_bias - logits, kth=topk - 1, axis=-1)
        ids = ids[:, :topk]
        weights = mx.softmax(mx.take_along_axis(logits, ids, axis=-1), axis=-1)
        latent = mx.broadcast_to(
            raw[:, None, : c.routed_dim], (n, topk, c.routed_dim)
        ).reshape(n * topk, 1, c.routed_dim)
        routes = ids.reshape(-1)
        is_sorted = n * topk >= _SORT_ROUTES
        if is_sorted:
            order = mx.argsort(routes)
            routes, latent = routes[order], latent[order]
        h = self.experts_in(latent, routes, is_sorted)
        h = h[..., 0::2] * nn.silu(h[..., 1::2])
        y = self.experts_out(h, routes, is_sorted)[:, 0]
        if is_sorted:
            y = y[mx.argsort(order)]
        y = (y.reshape(n, topk, -1) * weights[..., None]).sum(axis=1)
        return self.out_proj(y.astype(x.dtype))


class Layer(nn.Module):
    def __init__(self, c: LMConfig, layer: int, fmt: str):
        super().__init__()
        self.mixer_norm = mx.ones((c.dim,))
        self.mixer = GatedDeltaNet(c) if c.is_gdn(layer) else GlobalAttention(c)
        self.ffn_norm = mx.ones((c.dim,))
        self.ffn = LatentMoE(c, fmt) if c.is_moe(layer) else DenseFFN(c)


class ResidualBank:
    """Block attention residuals: a softmax mix of the completed blocks and the running one."""

    def __init__(self, queries: mx.array, eps: float):
        self.queries, self.eps = queries.T, eps
        self.blocks: list[mx.array] = []
        self.scores: list[mx.array] = []

    def _score(self, x: mx.array, queries: mx.array) -> mx.array:
        return _rms(x, None, self.eps) @ queries

    def store(self, x: mx.array) -> None:
        self.blocks.append(x.astype(mx.float32))
        self.scores.append(self._score(x, self.queries))

    def mix(self, x: mx.array, site: int) -> mx.array:
        if not self.blocks:
            return x.astype(mx.float32)
        scores = [s[:, site] for s in self.scores]
        scores.append(self._score(x, self.queries[:, site]))
        weights = mx.softmax(mx.stack(scores), axis=0)
        out = x * weights[-1][:, None]
        for i, block in enumerate(self.blocks):
            out = out + block * weights[i][:, None]
        return out


class Zonos3SmallLM(nn.Module):
    def __init__(self, c: LMConfig, experts: str):
        super().__init__()
        self.c = c
        self.embed_audio0 = nn.Embedding(c.audio_vocab, c.dim)
        self.embed_audio1 = nn.Embedding(c.audio_vocab, c.dim)
        self.embed_text = nn.Embedding(c.text_vocab + 1, c.dim)
        self.depth_queries = mx.zeros((2 * c.n_layers + 1, c.dim))
        self.layers = [Layer(c, i, experts) for i in range(c.n_layers)]
        self.norm = mx.ones((c.dim,))
        self.audio_head = nn.Linear(c.dim, c.n_codebooks * c.audio_vocab, bias=False)
        self.text_head = nn.Linear(c.dim, c.text_vocab, bias=False)

    def hidden(
        self,
        tokens: mx.array,
        state: LMState,
        context: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """Final hidden rows of ``tokens [n, 11]`` continuing ``state``.

        ``context`` = (row indices ``[g]`` within ``tokens``, compressed audio rows
        ``[g, dim]``) replaces the embeddings of those rows.
        """
        c, n = self.c, tokens.shape[0]
        if state.position + n > c.max_seqlen:
            raise ValueError(
                f"{state.position + n} rows exceed the model context {c.max_seqlen}"
            )
        dtype = self.embed_text.weight.dtype
        # Only codebooks 0 and 1 are fed back.
        x = (
            self.embed_audio0(tokens[:, 0]).astype(mx.float32)
            + self.embed_audio1(tokens[:, 1])
            + self.embed_text(tokens[:, c.n_codebooks])
        )
        if context is not None:
            x[context[0]] = context[1].astype(mx.float32)
        x = _rms(x, None, c.norm_eps).astype(dtype)
        bank = ResidualBank(self.depth_queries, c.norm_eps)
        for i, layer in enumerate(self.layers):
            mixed = _rms(bank.mix(x, 2 * i), layer.mixer_norm, c.norm_eps)
            h = layer.mixer(mixed.astype(dtype), i, state)
            if c.starts_block(i):
                bank.store(x)
            else:
                h = x + h
            mixed = _rms(bank.mix(h, 2 * i + 1), layer.ffn_norm, c.norm_eps)
            x = h + layer.ffn(mixed.astype(dtype))
            if n > 1:  # bound the prefill graph's memory
                mx.eval(x, state.arrays())
        state.position += n
        out = _rms(bank.mix(x, 2 * c.n_layers), self.norm, c.norm_eps)
        return out.astype(dtype)

    def _cap(self, logits: mx.array) -> mx.array:
        cap = self.c.loss_softcap
        return cap * mx.tanh(logits.astype(mx.float32) / cap)

    def audio_logits(self, hidden: mx.array) -> mx.array:
        return self._cap(self.audio_head(hidden)).reshape(
            *hidden.shape[:-1], self.c.n_codebooks, self.c.audio_vocab
        )

    def text_logits(self, hidden: mx.array) -> mx.array:
        return self._cap(self.text_head(hidden))
