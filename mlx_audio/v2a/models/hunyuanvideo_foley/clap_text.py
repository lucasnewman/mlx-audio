"""CLAP text encoder (laion/larger_clap_general, RoBERTa-base) in MLX.

HunyuanVideo-Foley conditions on ``last_hidden_state`` of ClapTextModelWithProjection's text
model (not the projected embedding). Parameter names are the Hugging Face checkpoint's
``text_model.*`` tensors with that prefix removed."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

PAD_ID = 1


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def __call__(self, x, bias):
        b, n, d = x.shape
        sh = lambda t: t.reshape(b, n, self.heads, -1).transpose(
            0, 2, 1, 3
        )  # noqa: E731
        q, k, v = sh(self.query(x)), sh(self.key(x)), sh(self.value(x))
        o = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1 / math.sqrt(q.shape[-1]), mask=bias
        )
        return o.transpose(0, 2, 1, 3).reshape(b, n, d)


class _Layer(nn.Module):
    def __init__(self, dim=768, heads=12, inner=3072, eps=1e-12):
        super().__init__()
        self.attention = {
            "self": _Attention(dim, heads),
            "output": {
                "dense": nn.Linear(dim, dim),
                "LayerNorm": nn.LayerNorm(dim, eps=eps),
            },
        }
        self.intermediate = {"dense": nn.Linear(dim, inner)}
        self.output = {
            "dense": nn.Linear(inner, dim),
            "LayerNorm": nn.LayerNorm(dim, eps=eps),
        }

    def __call__(self, x, bias):
        a = self.attention["self"](x, bias)
        x = self.attention["output"]["LayerNorm"](
            self.attention["output"]["dense"](a) + x
        )
        h = nn.gelu(self.intermediate["dense"](x))
        return self.output["LayerNorm"](self.output["dense"](h) + x)


class ClapTextEncoder(nn.Module):
    def __init__(
        self,
        vocab=50265,
        dim=768,
        layers=12,
        heads=12,
        inner=3072,
        max_pos=514,
        eps=1e-12,
    ):
        super().__init__()
        self.embeddings = {
            "word_embeddings": nn.Embedding(vocab, dim),
            "position_embeddings": nn.Embedding(max_pos, dim),
            "token_type_embeddings": nn.Embedding(1, dim),
            "LayerNorm": nn.LayerNorm(dim, eps=eps),
        }
        self.encoder = {
            "layer": [_Layer(dim, heads, inner, eps) for _ in range(layers)]
        }

    def __call__(self, input_ids: mx.array, attention_mask: mx.array) -> mx.array:
        """input_ids, attention_mask: [B, L] -> last_hidden_state [B, L, 768] (float32)."""
        e = self.embeddings
        not_pad = (input_ids != PAD_ID).astype(mx.int32)
        positions = (
            mx.cumsum(not_pad, axis=1) * not_pad + PAD_ID
        )  # RoBERTa: count after the pad id
        x = (
            e["word_embeddings"](input_ids)
            + e["position_embeddings"](positions)
            + e["token_type_embeddings"](mx.zeros_like(input_ids))
        )
        x = e["LayerNorm"](x)
        bias = ((1.0 - attention_mask.astype(mx.float32)) * -1e9)[:, None, None, :]
        for layer in self.encoder["layer"]:
            x = layer(x, bias)
        return x
