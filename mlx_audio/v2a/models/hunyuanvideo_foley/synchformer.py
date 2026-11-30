"""Synchformer visual features (MotionFormer, divided space-time attention) in MLX.

HunyuanVideo-Foley's sync stream: every 16-frame segment (25 fps, 224×224) becomes 8 vectors
of 768, one per pair of frames. Port of synchformer.py / motionformer.py / vit_helper.py
(feature extraction path only). Parameter names are the checkpoint's ``vfeat_extractor.*``
with that prefix removed."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

DIM, HEADS, FRAMES, GRID = 768, 12, 8, 14
SPATIAL = GRID * GRID  # 196 patches a frame


def _attend(q, k, v):
    """q, k, v: [N, heads, L, d] (q already scaled) -> [N, heads, Lq, d]."""
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0)


class DividedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.proj = nn.Linear(DIM, DIM)

    def __call__(self, x, mode: str):
        """x: [B, 1 + 8*196, D]. ``time``: each location attends across the 8 frames;
        ``space``: each frame attends across its 196 patches; both also see the CLS token.
        """
        b, n, d = x.shape
        hd = d // HEADS
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        heads = lambda t: t.reshape(b, -1, HEADS, hd).transpose(
            0, 2, 1, 3
        )  # noqa: E731
        q, k, v = heads(q) * hd**-0.5, heads(k), heads(v)  # [B, H, N, d]
        cls_out = _attend(q[:, :, :1], k, v)  # CLS sees everything
        qs, ks, vs = (
            t[:, :, 1:].reshape(b, HEADS, FRAMES, SPATIAL, hd) for t in (q, k, v)
        )
        if mode == "time":  # groups = (b, location), sequence = frames
            grp = lambda t: t.transpose(0, 3, 1, 2, 4).reshape(
                b * SPATIAL, HEADS, FRAMES, hd
            )  # noqa: E731
            r = SPATIAL
        else:  # groups = (b, frame), sequence = patches
            grp = lambda t: t.transpose(0, 2, 1, 3, 4).reshape(
                b * FRAMES, HEADS, SPATIAL, hd
            )  # noqa: E731
            r = FRAMES
        qg, kg, vg = grp(qs), grp(ks), grp(vs)
        cls_k = mx.repeat(k[:, :, :1], r, axis=0)
        cls_v = mx.repeat(v[:, :, :1], r, axis=0)
        out = _attend(
            qg, mx.concatenate([cls_k, kg], 2), mx.concatenate([cls_v, vg], 2)
        )
        if mode == "time":
            out = out.reshape(b, SPATIAL, HEADS, FRAMES, hd).transpose(0, 2, 3, 1, 4)
        else:
            out = out.reshape(b, FRAMES, HEADS, SPATIAL, hd).transpose(0, 2, 1, 3, 4)
        out = mx.concatenate(
            [cls_out, out.reshape(b, HEADS, FRAMES * SPATIAL, hd)], axis=2
        )
        return self.proj(out.transpose(0, 2, 1, 3).reshape(b, n, d))


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)

    def __call__(self, x):
        return self.fc2(nn.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (
            nn.LayerNorm(DIM, eps=1e-6) for _ in range(3)
        )
        self.attn, self.timeattn, self.mlp = (
            DividedAttention(),
            DividedAttention(),
            _Mlp(),
        )

    def __call__(self, x):
        x = x + self.timeattn(self.norm3(x), "time")
        x = x + self.attn(self.norm1(x), "space")
        return x + self.mlp(self.norm2(x))


class SpatialAgg(nn.Module):
    """nn.TransformerEncoderLayer(norm_first=True, gelu, eps 1e-6) over [CLS, 196 patches]; keeps CLS."""

    def __init__(self):
        super().__init__()
        self.cls_token = mx.zeros((1, 1, DIM))
        self.self_attn = {
            "in_proj_weight": mx.zeros((3 * DIM, DIM)),
            "in_proj_bias": mx.zeros((3 * DIM,)),
            "out_proj": nn.Linear(DIM, DIM),
        }
        self.linear1, self.linear2 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)
        self.norm1, self.norm2 = nn.LayerNorm(DIM, eps=1e-6), nn.LayerNorm(
            DIM, eps=1e-6
        )

    def __call__(self, x):
        n = x.shape[0]
        x = mx.concatenate([mx.broadcast_to(self.cls_token, (n, 1, DIM)), x], axis=1)
        h = self.norm1(x)
        w, bias = self.self_attn["in_proj_weight"], self.self_attn["in_proj_bias"]
        q, k, v = mx.split(h @ w.T + bias, 3, axis=-1)
        sh = lambda t: t.reshape(n, -1, HEADS, DIM // HEADS).transpose(
            0, 2, 1, 3
        )  # noqa: E731
        o = mx.fast.scaled_dot_product_attention(
            sh(q), sh(k), sh(v), scale=(DIM // HEADS) ** -0.5
        )
        x = x + self.self_attn["out_proj"](o.transpose(0, 2, 1, 3).reshape(n, -1, DIM))
        x = x + self.linear2(nn.gelu(self.linear1(self.norm2(x))))
        return x[:, 0]


class SyncVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = mx.zeros((1, 1, DIM))
        self.pos_embed = mx.zeros((1, 1 + SPATIAL, DIM))
        self.temp_embed = mx.zeros((1, FRAMES, DIM))
        self.patch_embed_3d = {
            "proj": nn.Conv3d(3, DIM, (2, 16, 16), stride=(2, 16, 16))
        }
        self.blocks = [Block() for _ in range(12)]
        self.norm = nn.LayerNorm(DIM, eps=1e-6)
        self.spatial_attn_agg = SpatialAgg()

    def __call__(self, segments: mx.array) -> mx.array:
        """segments: [N, 16, 224, 224, 3] normalised to [-1, 1] -> [N, 8, 768]."""
        n = segments.shape[0]
        x = self.patch_embed_3d["proj"](segments)  # [N, 8, 14, 14, D]
        x = x.reshape(n, FRAMES * SPATIAL, DIM)  # frame-major, like torch's flatten
        pos = mx.concatenate(
            [
                self.pos_embed[:, :1],
                mx.tile(self.pos_embed[:, 1:], (1, FRAMES, 1))
                + mx.repeat(self.temp_embed, SPATIAL, axis=1),
            ],
            axis=1,
        )
        x = (
            mx.concatenate([mx.broadcast_to(self.cls_token, (n, 1, DIM)), x], axis=1)
            + pos
        )
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x[:, 1:])  # [N, 8*196, D]
        x = x.reshape(n * FRAMES, SPATIAL, DIM)
        return self.spatial_attn_agg(x).reshape(n, FRAMES, DIM)
