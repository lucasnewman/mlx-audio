"""Causal 12 Hz codec decoder for Libra-TTS (float32 head, float16 body)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import CodecConfig


def _snake(x: mx.array, p: Dict[str, mx.array]) -> mx.array:
    xf = x.astype(mx.float32)
    return (xf + p["ib"] * mx.square(mx.sin(xf * p["a"]))).astype(x.dtype)


def _causal_conv(
    x: mx.array, c: Dict[str, mx.array], hist: mx.array, dilation: int = 1
) -> Tuple[mx.array, mx.array]:
    """Causal 1D conv given previous `(k - 1) * dilation` inputs -> `(y, new_hist)`."""
    w, b = c["w"], c["b"]
    t_len, span = x.shape[1], hist.shape[1]
    xp = mx.concatenate([hist, x], axis=1) if span else x
    if w.dtype == mx.float32:  # [O, K, I]
        y = mx.conv1d(xp, w, dilation=dilation) + b
    else:  # [K, I, O]
        y = mx.addmm(b, xp[:, 0:t_len, :], w[0])
        for j in range(1, w.shape[0]):
            y = mx.addmm(y, xp[:, j * dilation : j * dilation + t_len, :], w[j])
    return y, xp[:, xp.shape[1] - span :]


def _conv_shape(c: Dict[str, mx.array], dilation: int = 1) -> Tuple[int, int]:
    w = c["w"]
    k, in_ch = (
        (w.shape[1], w.shape[2]) if w.dtype == mx.float32 else (w.shape[0], w.shape[1])
    )
    return (k - 1) * dilation, in_ch


def _rotate_half(x: mx.array) -> mx.array:
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def _transformer(
    x: mx.array,
    params: Dict[str, mx.array],
    cos: mx.array,
    sin: mx.array,
    mask: mx.array,
    keys: List[mx.array],
    values: List[mx.array],
    cfg: CodecConfig,
) -> Tuple[mx.array, List[mx.array], List[mx.array]]:
    batch, seq_len, _ = x.shape
    n_heads = cfg.num_attention_heads
    hd = cfg.head_dim
    eps = cfg.rms_norm_eps
    inter = cfg.intermediate_size
    keep = cfg.sliding_window - 1
    dt = x.dtype
    k_out, v_out = [], []
    x = mx.addmm(params["in_b"], x, params["in_w"])
    for lp, pk, pv in zip(params["layers"], keys, values):
        h = mx.fast.rms_norm(x, lp["ln1"], eps)
        qkv = (
            (h @ lp["wqkv"])
            .reshape(batch, seq_len, 3, n_heads, hd)
            .transpose(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0].astype(mx.float32), qkv[1].astype(mx.float32), qkv[2]
        q = (q * cos + _rotate_half(q) * sin).astype(dt)
        k = mx.concatenate([pk, (k * cos + _rotate_half(k) * sin).astype(dt)], axis=2)
        v = mx.concatenate([pv, v], axis=2)
        k_out.append(k[:, :, k.shape[2] - keep :])
        v_out.append(v[:, :, v.shape[2] - keep :])
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5, mask=mask)
        x = x + lp["ls1"] * (
            a.transpose(0, 2, 1, 3).reshape(batch, seq_len, n_heads * hd) @ lp["wo"]
        )
        h = mx.fast.rms_norm(x, lp["ln2"], eps)
        gu = h @ lp["wgu"]
        gt, up = gu[..., :inter].astype(mx.float32), gu[..., inter:]
        x = x + lp["ls2"] * (((gt * mx.sigmoid(gt)).astype(dt) * up) @ lp["wd"])
    return (
        mx.addmm(
            params["out_b"], mx.fast.rms_norm(x, params["norm"], eps), params["out_w"]
        ),
        k_out,
        v_out,
    )


def _upsample(
    x: mx.array, u_params: Dict[str, mx.array], hist: mx.array, ratio: int
) -> Tuple[mx.array, mx.array]:
    batch, t_len, channels = x.shape
    x = mx.addmm(u_params["tb"], x, u_params["tw"]).reshape(
        batch, ratio * t_len, channels
    )
    t_len = ratio * t_len
    xp = mx.concatenate([hist, x], axis=1)  # depthwise causal conv k=7
    w = u_params["dw_w"]
    y = u_params["dw_b"] + xp[:, 0:t_len, :] * w[0]
    for j in range(1, w.shape[0]):
        y = y + xp[:, j : j + t_len, :] * w[j]
    y = mx.fast.layer_norm(y, u_params["ln_w"], u_params["ln_b"], 1e-6)
    y = mx.addmm(u_params["b1"], y, u_params["w1"]).astype(mx.float32)
    y = (0.5 * y * (1.0 + mx.erf(y * (1.0 / np.sqrt(2.0))))).astype(x.dtype)
    return (
        x + u_params["gamma"] * mx.addmm(u_params["b2"], y, u_params["w2"]),
        xp[:, xp.shape[1] - (w.shape[0] - 1) :],
    )


def _block(
    x: mx.array,
    b_params: Dict[str, mx.array],
    rate: int,
    prev: mx.array,
    res: List[mx.array],
) -> Tuple[mx.array, mx.array, List[mx.array]]:
    batch, t_len, _ = x.shape
    x = _snake(x, b_params["snake"])
    xs = mx.concatenate([prev, x], axis=1)[:, :t_len, :]
    y = mx.addmm(mx.addmm(b_params["tb"], x, b_params["tw_a"]), xs, b_params["tw_b"])
    x2 = y.reshape(batch, t_len * rate, y.shape[-1] // rate)
    res2 = []
    for r_params, dilation, hist in zip(b_params["res"], (1, 3, 9), res):
        h, hist = _causal_conv(
            _snake(x2, r_params["s1"]), r_params["c1"], hist, dilation
        )
        x2 = mx.addmm(x2 + r_params["b2"], _snake(h, r_params["s2"]), r_params["w2"])
        res2.append(hist)
    return x2, x[:, t_len - 1 :], res2


def _decode_step(
    params: Dict[str, dict],
    state: Dict[str, object],
    codes: mx.array,
    cos: mx.array,
    sin: mx.array,
    mask: mx.array,
    cfg: CodecConfig,
) -> Tuple[mx.array, Dict[str, object]]:
    """Decode `codes` `[1, n, Q]` with carried state -> `(waveform [1, n*rate], new_state)`."""
    head, body = params["head"], params["body"]
    n_q = codes.shape[-1]
    offs = mx.arange(n_q - 1, dtype=mx.int32) * cfg.codebook_size
    h = (
        head["cb_first"][codes[..., 0]] @ head["proj_first"]
        + head["cb_rest"][codes[..., 1:] + offs].sum(axis=2) @ head["proj_rest"]
    )
    h, pre = _causal_conv(h, head["pre_conv"], state["pre"])
    h, k_out, v_out = _transformer(
        h, head["tr"], cos, sin, mask, state["K"], state["V"], cfg
    )
    up_out = []
    for u_params, ratio, hist in zip(head["up"], cfg.upsampling_ratios, state["up"]):
        h, hist = _upsample(h, u_params, hist, ratio)
        up_out.append(hist)
    h, conv0 = _causal_conv(h, head["conv0"], state["conv0"])
    h = h.astype(body["blocks"][0]["tw_a"].dtype)
    prev_out, res_out = [], []
    for b_params, rate, pb, rb in zip(
        body["blocks"], cfg.upsample_rates, state["prev"], state["res"]
    ):
        h, pb, rb = _block(h, b_params, rate, pb, rb)
        prev_out.append(pb)
        res_out.append(rb)
    h = _snake(h, body["snake_out"])
    t_len = h.shape[1]
    z = mx.concatenate(
        [state["out"], (h @ body["conv_out"]["w"]).astype(mx.float32)], axis=1
    )
    y = z[:, 0:t_len, 0]
    for j in range(1, body["conv_out"]["w"].shape[1]):
        y = y + z[:, j : j + t_len, j]
    new_state = {
        "pre": pre,
        "K": k_out,
        "V": v_out,
        "up": up_out,
        "conv0": conv0,
        "prev": prev_out,
        "res": res_out,
        "out": z[:, t_len:],
    }
    return mx.clip(y + body["conv_out"]["b"], -1.0, 1.0), new_state


class CodecConvWeights(nn.Module):
    def __init__(
        self,
        w_shape: Tuple[int, ...],
        b_shape: Tuple[int, ...],
        w_dtype: mx.Dtype,
        b_dtype: mx.Dtype | None = None,
    ):
        super().__init__()
        self.w = mx.zeros(w_shape, dtype=w_dtype)
        self.b = mx.zeros(b_shape, dtype=b_dtype or w_dtype)


class CodecSnake(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.a = mx.ones((channels,), dtype=mx.float32)
        self.ib = mx.ones((channels,), dtype=mx.float32)


class CodecTransformerLayer(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        h = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        inter = cfg.intermediate_size
        self.ln1 = mx.ones((h,), dtype=mx.float32)
        self.ln2 = mx.ones((h,), dtype=mx.float32)
        self.ls1 = mx.ones((h,), dtype=mx.float32)
        self.ls2 = mx.ones((h,), dtype=mx.float32)
        self.wqkv = mx.zeros((h, 3 * q_dim), dtype=mx.float32)
        self.wo = mx.zeros((q_dim, h), dtype=mx.float32)
        self.wgu = mx.zeros((h, 2 * inter), dtype=mx.float32)
        self.wd = mx.zeros((inter, h), dtype=mx.float32)


class CodecTransformer(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.in_w = mx.zeros((cfg.latent_dim, cfg.hidden_size), dtype=mx.float32)
        self.in_b = mx.zeros((cfg.hidden_size,), dtype=mx.float32)
        self.layers = [CodecTransformerLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = mx.ones((cfg.hidden_size,), dtype=mx.float32)
        self.out_w = mx.zeros((cfg.hidden_size, cfg.latent_dim), dtype=mx.float32)
        self.out_b = mx.zeros((cfg.latent_dim,), dtype=mx.float32)


class CodecUpsampleStage(nn.Module):
    def __init__(self, dim: int, ratio: int):
        super().__init__()
        self.tw = mx.zeros((dim, ratio * dim), dtype=mx.float32)
        self.tb = mx.zeros((ratio * dim,), dtype=mx.float32)
        self.dw_w = mx.zeros((7, dim), dtype=mx.float32)
        self.dw_b = mx.zeros((dim,), dtype=mx.float32)
        self.ln_w = mx.ones((dim,), dtype=mx.float32)
        self.ln_b = mx.zeros((dim,), dtype=mx.float32)
        self.w1 = mx.zeros((dim, 4 * dim), dtype=mx.float32)
        self.b1 = mx.zeros((4 * dim,), dtype=mx.float32)
        self.w2 = mx.zeros((4 * dim, dim), dtype=mx.float32)
        self.b2 = mx.zeros((dim,), dtype=mx.float32)
        self.gamma = mx.ones((dim,), dtype=mx.float32)


class CodecHead(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.cb_first = mx.zeros(
            (cfg.codebook_size, cfg.codebook_dim), dtype=mx.float32
        )
        self.cb_rest = mx.zeros(
            ((cfg.num_quantizers - 1) * cfg.codebook_size, cfg.codebook_dim),
            dtype=mx.float32,
        )
        self.proj_first = mx.zeros(
            (cfg.codebook_dim, cfg.hidden_size), dtype=mx.float32
        )
        self.proj_rest = mx.zeros((cfg.codebook_dim, cfg.hidden_size), dtype=mx.float32)
        self.pre_conv = CodecConvWeights(
            (cfg.latent_dim, 3, cfg.hidden_size), (cfg.latent_dim,), mx.float32
        )
        self.tr = CodecTransformer(cfg)
        self.up = [
            CodecUpsampleStage(cfg.latent_dim, ratio) for ratio in cfg.upsampling_ratios
        ]
        self.conv0 = CodecConvWeights(
            (cfg.decoder_dim, 7, cfg.latent_dim), (cfg.decoder_dim,), mx.float32
        )


class CodecResUnit(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.s1 = CodecSnake(channels)
        self.c1 = CodecConvWeights((7, channels, channels), (channels,), mx.float16)
        self.s2 = CodecSnake(channels)
        self.w2 = mx.zeros((channels, channels), dtype=mx.float16)
        self.b2 = mx.zeros((channels,), dtype=mx.float16)


class CodecDecoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rate: int):
        super().__init__()
        self.snake = CodecSnake(in_dim)
        self.tw_a = mx.zeros((in_dim, rate * out_dim), dtype=mx.float16)
        self.tw_b = mx.zeros((in_dim, rate * out_dim), dtype=mx.float16)
        self.tb = mx.zeros((rate * out_dim,), dtype=mx.float16)
        self.res = [CodecResUnit(out_dim) for _ in range(3)]


class CodecBody(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        blocks = []
        dim = cfg.decoder_dim
        for rate in cfg.upsample_rates:
            out_dim = dim // 2
            blocks.append(CodecDecoderBlock(dim, out_dim, rate))
            dim = out_dim
        self.blocks = blocks
        self.snake_out = CodecSnake(dim)
        self.conv_out = CodecConvWeights((dim, 7), (1,), mx.float16, b_dtype=mx.float32)


class CodecDecoder(nn.Module):
    """Causal 12 Hz codec decoder with exact chunked streaming state.

    Parameters mirror `codec.safetensors` (`head.*` in float32, `body.*` in float16
    with float32 SnakeBeta parameters and output bias).
    """

    CHUNK = 12  # frames (0.96 s) per compiled decode step

    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.head = CodecHead(cfg)
        self.body = CodecBody(cfg)
        self._config = cfg
        hd = cfg.head_dim
        theta = float(cfg.rope_theta)
        self._inv = np.float32(1.0) / (
            np.float32(theta)
            ** (np.arange(0, hd, 2).astype(np.float32) / np.float32(hd))
        )
        self._compiled_step = None

    def _get_step_fn(self):
        if self._compiled_step is None:
            cfg = self._config
            self._compiled_step = mx.compile(
                lambda p, s, codes, cos, sin, mask: _decode_step(
                    p, s, codes, cos, sin, mask, cfg
                )
            )
        return self._compiled_step

    def initial_state(self) -> Dict[str, object]:
        params = self.parameters()
        head, body, cfg = params["head"], params["body"], self._config
        hdt = head["proj_first"].dtype
        bdt = body["blocks"][0]["tw_a"].dtype

        def zeros(shape: Tuple[int, ...], dt: mx.Dtype) -> mx.array:
            return mx.zeros((1,) + shape, dtype=dt)

        kv = (cfg.num_attention_heads, cfg.sliding_window - 1, cfg.head_dim)
        n_tr = len(head["tr"]["layers"])
        return {
            "pre": zeros(_conv_shape(head["pre_conv"]), hdt),
            "K": [zeros(kv, hdt) for _ in range(n_tr)],
            "V": [zeros(kv, hdt) for _ in range(n_tr)],
            "up": [
                zeros((u["dw_w"].shape[0] - 1, u["ln_w"].shape[0]), hdt)
                for u in head["up"]
            ],
            "conv0": zeros(_conv_shape(head["conv0"]), hdt),
            "prev": [zeros((1, b["tw_a"].shape[0]), bdt) for b in body["blocks"]],
            "res": [
                [
                    zeros(_conv_shape(r["c1"], d), bdt)
                    for r, d in zip(b["res"], (1, 3, 9))
                ]
                for b in body["blocks"]
            ],
            "out": zeros(
                (body["conv_out"]["w"].shape[1] - 1, body["conv_out"]["w"].shape[1]),
                mx.float32,
            ),
        }

    def aux(self, start: int, n: int) -> Tuple[mx.array, mx.array, mx.array]:
        win = self._config.sliding_window
        ang = (
            np.arange(start, start + n, dtype=np.float32)[:, None] * self._inv[None, :]
        )
        emb = np.concatenate([ang, ang], axis=-1).astype(np.float64)
        q = start + np.arange(n)[:, None]
        k = start - (win - 1) + np.arange(win - 1 + n)[None, :]
        mask = (k >= 0) & (k <= q) & (k > q - win)
        return (
            mx.array(np.cos(emb).astype(np.float32)),
            mx.array(np.sin(emb).astype(np.float32)),
            mx.array(mask),
        )

    def decode_chunk(
        self,
        state: Dict[str, object],
        codes: np.ndarray | mx.array,
        start: int,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Decode a chunk of frames `[T, Q]` from causal `state` at frame offset `start`."""
        c = np.clip(np.asarray(codes, dtype=np.int32), 0, None)
        if c.shape[0] == 0:
            return np.zeros(0, dtype=np.float32), state
        params = self.parameters()
        step_fn = self._get_step_fn()
        out = []
        pos = start
        for offset in range(0, c.shape[0], self.CHUNK):
            seg = c[offset : offset + self.CHUNK]
            y, state = step_fn(
                params, state, mx.array(seg[None]), *self.aux(pos, len(seg))
            )
            mx.eval(y, state)
            out.append(np.asarray(y[0], dtype=np.float32))
            pos += len(seg)
        return np.concatenate(out) if len(out) > 1 else out[0], state

    def decode(self, codes: np.ndarray | mx.array) -> np.ndarray:
        """Decode all frames `[T, Q]` into 1D float32 audio in `[-1, 1]`."""
        wav, _ = self.decode_chunk(self.initial_state(), codes, 0)
        return wav
