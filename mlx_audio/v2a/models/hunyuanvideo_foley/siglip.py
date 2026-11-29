"""SigLIP2 vision tower (google/siglip2-base-patch16-512) in MLX.

HunyuanVideo-Foley takes ``get_image_features`` = the attention-pooling head's output, one
768-d vector per frame (8 frames a second). Parameter names follow the Hugging Face
``vision_model.*`` tensors with that prefix removed."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


class _Attn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (
            nn.Linear(dim, dim) for _ in range(4)
        )

    def __call__(self, x):
        b, n, d = x.shape
        sh = lambda t: t.reshape(b, n, self.heads, -1).transpose(
            0, 2, 1, 3
        )  # noqa: E731
        o = mx.fast.scaled_dot_product_attention(
            sh(self.q_proj(x)),
            sh(self.k_proj(x)),
            sh(self.v_proj(x)),
            scale=1 / math.sqrt(d // self.heads),
        )
        return self.out_proj(o.transpose(0, 2, 1, 3).reshape(b, n, d))


class _MLP(nn.Module):
    def __init__(self, dim, inner):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, inner), nn.Linear(inner, dim)

    def __call__(self, x):
        return self.fc2(nn.gelu_approx(self.fc1(x)))


class _Layer(nn.Module):
    def __init__(self, dim, heads, inner, eps):
        super().__init__()
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(dim, eps=eps), nn.LayerNorm(
            dim, eps=eps
        )
        self.self_attn, self.mlp = _Attn(dim, heads), _MLP(dim, inner)

    def __call__(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class _Head(nn.Module):
    """Multihead attention pooling: one learned query attends over all patches."""

    def __init__(self, dim, heads, inner, eps):
        super().__init__()
        self.heads = heads
        self.probe = mx.zeros((1, 1, dim))
        self.attention = {
            "in_proj_weight": mx.zeros((3 * dim, dim)),
            "in_proj_bias": mx.zeros((3 * dim,)),
            "out_proj": nn.Linear(dim, dim),
        }
        self.layernorm = nn.LayerNorm(dim, eps=eps)
        self.mlp = _MLP(dim, inner)

    def __call__(self, x):
        b, n, d = x.shape
        w, bias = self.attention["in_proj_weight"], self.attention["in_proj_bias"]
        q = mx.broadcast_to(self.probe, (b, 1, d)) @ w[:d].T + bias[:d]
        k = x @ w[d : 2 * d].T + bias[d : 2 * d]
        v = x @ w[2 * d :].T + bias[2 * d :]
        sh = lambda t: t.reshape(b, t.shape[1], self.heads, -1).transpose(
            0, 2, 1, 3
        )  # noqa: E731
        o = mx.fast.scaled_dot_product_attention(
            sh(q), sh(k), sh(v), scale=1 / math.sqrt(d // self.heads)
        )
        o = self.attention["out_proj"](o.transpose(0, 2, 1, 3).reshape(b, 1, d))
        o = o + self.mlp(self.layernorm(o))
        return o[:, 0]


class SiglipVision(nn.Module):
    def __init__(
        self, dim=768, layers=12, heads=12, inner=3072, patch=16, image=512, eps=1e-6
    ):
        super().__init__()
        self.patch = patch
        self.embeddings = {
            "patch_embedding": nn.Conv2d(3, dim, patch, stride=patch),
            "position_embedding": nn.Embedding((image // patch) ** 2, dim),
        }
        self.encoder = {
            "layers": [_Layer(dim, heads, inner, eps) for _ in range(layers)]
        }
        self.post_layernorm = nn.LayerNorm(dim, eps=eps)
        self.head = _Head(dim, heads, inner, eps)

    def __call__(self, pixels: mx.array) -> mx.array:
        """pixels: [B, H, W, 3] normalised to [-1, 1] (channels last) -> [B, 768] pooled features."""
        x = self.embeddings["patch_embedding"](pixels)  # [B, h, w, D]
        b, h, w, d = x.shape
        x = x.reshape(b, h * w, d) + self.embeddings["position_embedding"].weight[None]
        for layer in self.encoder["layers"]:
            x = layer(x)
        return self.head(self.post_layernorm(x))
