# Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so)
# Adapted from naklecha/caramel-2 (Apache-2.0). See README.md.
# Modified for MLX Audio's checkpoint loader and generation API.

import math
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> Tuple[mx.array, mx.array]:
    dtype = q.dtype
    qf, kf = q.astype(mx.float32), k.astype(mx.float32)
    return ((qf * cos) + (_rotate_half(qf) * sin)).astype(dtype), (
        (kf * cos) + (_rotate_half(kf) * sin)
    ).astype(dtype)


class RotaryTable:
    def __init__(
        self,
        head_dim: int,
        theta: float,
        max_pos: int,
        orig_max_pos: int,
        short_factor: List[float],
        long_factor: List[float],
        cache_len: int,
    ):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (
            theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
        )
        ext = np.array(
            long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32
        )
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = mx.array(np.cos(angles) * factor, dtype=mx.float32)
        self.sin = mx.array(np.sin(angles) * factor, dtype=mx.float32)

    def slice(self, length: int, offset: int = 0) -> Tuple[mx.array, mx.array]:
        return self.cos[offset : offset + length], self.sin[offset : offset + length]

    def at(self, pos: mx.array) -> Tuple[mx.array, mx.array]:
        return self.cos[pos][None, None, None, :], self.sin[pos][None, None, None, :]


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim**-0.5
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def __call__(
        self,
        x: mx.array,
        rope: Optional[Tuple[mx.array, mx.array]],
        causal: bool,
        past_kv: Optional[Tuple[mx.array, mx.array]] = None,
    ):
        B, L, _ = x.shape
        q, k, v = mx.split(
            self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1
        )
        q = q.reshape(B, L, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if past_kv is not None:
            k = mx.concatenate([past_kv[0], k], axis=2)
            v = mx.concatenate([past_kv[1], v], axis=2)
        mask = "causal" if (causal and (L > 1 or past_kv is not None)) else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, self.q_dim)), (k, v)

    def step(
        self,
        x: mx.array,
        rope: Optional[Tuple[mx.array, mx.array]],
        kc: mx.array,
        vc: mx.array,
        pos: mx.array,
        mask: mx.array,
    ):
        B = x.shape[0]
        q, k, v = mx.split(
            self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1
        )
        q = q.reshape(B, 1, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        idx = mx.arange(kc.shape[2], dtype=mx.int32)[None, None, :, None]
        w = idx == pos
        kc = mx.where(w, k, kc)
        vc = mx.where(w, v, vc)
        out = mx.fast.scaled_dot_product_attention(
            q, kc, vc, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, 1, self.q_dim)), kc, vc


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g, u = mx.split(self.gate_up_proj(x), [self.intermediate], axis=-1)
        return self.down_proj(nn.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        eps: float,
    ):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)

    def __call__(
        self,
        x: mx.array,
        rope,
        causal: bool,
        past_kv: Optional[Tuple[mx.array, mx.array]] = None,
    ):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(
        self,
        x: mx.array,
        rope,
        kc: mx.array,
        vc: mx.array,
        pos: mx.array,
        mask: mx.array,
    ):
        h, kc, vc = self.self_attn.step(
            self.input_layernorm(x), rope, kc, vc, pos, mask
        )
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kc, vc


class TransformerStack(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        layers: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        eps: float,
        vocab_size: int = 0,
        rope: Optional[RotaryTable] = None,
    ):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = [
            TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps)
            for _ in range(layers)
        ]
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self._rope = rope

    def __call__(
        self,
        x: mx.array,
        causal: bool = True,
        past_kvs: Optional[Tuple[mx.array, mx.array]] = None,
        pos_offset: int = 0,
    ):
        rope = (
            self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        )
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(
        self,
        x: mx.array,
        kcs: List[mx.array],
        vcs: List[mx.array],
        pos: mx.array,
        mask: mx.array,
    ):
        rope = self._rope.at(pos) if self._rope is not None else None
        nks, nvs = [], []
        for i, layer in enumerate(self.layers):
            x, kc, vc = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
            nks.append(kc)
            nvs.append(vc)
        return self.norm(x), nks, nvs


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.tanh(self.in_proj(x))
        return self.out_proj(mx.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(
        self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int
    ):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = mx.zeros((1, 1, 1, h), dtype=mx.bfloat16)
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(
            h,
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_heads"],
            kv_heads,
            cfg["head_dim"],
            eps,
            rope=rope,
        )

    def __call__(self, x: mx.array) -> mx.array:
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = mx.broadcast_to(
            self.special_token.astype(h.dtype), (B, T, 1, h.shape[-1])
        )
        out, _ = self.encoder(
            mx.concatenate([cls, h], axis=2).reshape(B * T, P + 1, h.shape[-1]),
            causal=False,
        )
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(
        self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int
    ):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(
            h,
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_heads"],
            kv_heads,
            cfg["head_dim"],
            eps,
            rope=rope,
        )

    def _sin_emb(self, val: float) -> mx.array:
        half = self.hidden // 2
        freq = np.exp(
            np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1))
        )
        ang = 1000.0 * float(val) * freq
        return mx.array(
            np.concatenate([np.sin(ang), np.cos(ang)])[None, :], dtype=mx.bfloat16
        )

    def time_table(self, t_span: np.ndarray) -> mx.array:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        table = mx.stack(
            [self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]], axis=0
        )[:, :, None, :]
        mx.eval(table)
        return table

    def velocity(
        self, x: mx.array, both_mu: mx.array, t_emb: mx.array, both_cond: mx.array
    ) -> mx.array:
        xp = self.in_proj(x)
        seq = mx.concatenate(
            [
                both_mu,
                mx.broadcast_to(t_emb, (both_mu.shape[0], 1, self.hidden)),
                both_cond,
                mx.concatenate([xp, xp], axis=0),
            ],
            axis=1,
        )
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1 :, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(
            b["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            cfg["max_length"],
        )
        local_rope = RotaryTable(
            cfg["flow"]["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            64,
        )
        self.base_lm = TransformerStack(
            b["hidden_size"],
            b["intermediate_size"],
            b["num_layers"],
            b["num_heads"],
            b["num_kv_heads"],
            b["head_dim"],
            b["rms_eps"],
            vocab_size=b["vocab_size"],
            rope=lm_rope,
        )
        self.residual_lm = TransformerStack(
            b["hidden_size"],
            b["intermediate_size"],
            b["residual_layers"],
            b["num_heads"],
            b["num_kv_heads"],
            b["head_dim"],
            b["rms_eps"],
            rope=None if b["residual_no_rope"] else lm_rope,
        )
        self.feat_encoder = PatchEncoder(
            cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"]
        )
        self.estimator = FlowEstimator(
            cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"]
        )
        self.fsq_layer = BottleneckQuantizer(
            b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"]
        )
        self.enc_to_lm_proj = nn.Linear(
            cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True
        )
        self.lm_to_dit_proj = nn.Linear(
            b["hidden_size"], cfg["flow"]["hidden_size"], bias=True
        )
        self.res_to_dit_proj = nn.Linear(
            b["hidden_size"], cfg["flow"]["hidden_size"], bias=True
        )
        self.fusion_concat_proj = nn.Linear(
            b["hidden_size"] * 2, b["hidden_size"], bias=True
        )
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)
