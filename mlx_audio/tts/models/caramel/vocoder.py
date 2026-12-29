# Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so)
# Adapted from naklecha/caramel-2 (Apache-2.0). See README.md.
# Modified for MLX Audio's checkpoint loader and generation API.

import math
from pathlib import Path
from typing import List, Optional

import mlx.core as mx


def _snake(x: mx.array, a: mx.array) -> mx.array:
    s = mx.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(
    x: mx.array, w: mx.array, b: mx.array, pad: int, dil: int = 1, groups: int = 1
) -> mx.array:
    if pad > 0:
        x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
    return mx.conv1d(x, w, stride=1, padding=0, dilation=dil, groups=groups) + b


class CaramelVocoder:
    def __init__(self, path: Path, rates: List[int], lazy: bool = False):
        sd = {k: v.astype(mx.float32) for k, v in mx.load(str(path)).items()}
        self.rates = rates
        self.in0_w, self.in0_b, self.in0_g = (
            sd["in0.w"],
            sd["in0.b"],
            int(sd["in0.w"].shape[0]),
        )
        self.in1_w, self.in1_b = sd["in1.w"], sd["in1.b"]
        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                rus.append(
                    (
                        sd[f"{rp}.a0"],
                        sd[f"{rp}.w1"],
                        sd[f"{rp}.b1"],
                        int(sd[f"{rp}.w1"].shape[0]),
                        dil,
                        6 * dil,
                        sd[f"{rp}.a2"],
                        sd[f"{rp}.w3"],
                        sd[f"{rp}.b3"],
                    )
                )
            self.blocks.append(
                (
                    sd[f"{bp}.sr_scale"],
                    sd[f"{bp}.sr_bias"],
                    sd[f"{bp}.up_a"],
                    sd[f"{bp}.up_w"],
                    sd[f"{bp}.up_b"],
                    stride,
                    pad * 2 - (stride % 2),
                    rus,
                )
            )
        self.out_a, self.out_w, self.out_b = sd["out.a"], sd["out.w"], sd["out.b"]
        if not lazy:
            mx.eval(*sd.values())

    def decode(self, latents: mx.array, state: Optional[dict] = None) -> mx.array:
        """Decode a full utterance or carry convolution history between live chunks."""

        def causal(key, x, w, b, pad, groups=1, dil=1):
            if state is not None:
                # The next chunk needs exactly the inputs covered by left padding.
                if key in state:
                    x = mx.concatenate([state[key], x], axis=1)
                else:
                    x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
                state[key] = x[:, -pad:, :]
                pad = 0
            return _cconv(x, w, b, pad=pad, dil=dil, groups=groups)

        x = causal(
            "in", latents.astype(mx.float32), self.in0_w, self.in0_b, 6, self.in0_g
        )
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(
            self.blocks
        ):
            x = _snake(x * sr_s + sr_b, up_a)
            x = mx.conv_transpose1d(x, up_w, stride=stride, padding=0)
            if state is not None and trim:
                # A transposed convolution overlaps the next block by one stride.
                # Accumulate that tail before bias or the nonlinear residual layers.
                tail = x[:, -trim:, :]
                x = x[:, :-trim, :]
                if i in state:
                    x = mx.concatenate(
                        [x[:, :trim, :] + state[i], x[:, trim:, :]], axis=1
                    )
                state[i] = tail
            elif trim:
                x = x[:, :-trim, :]
            x = x + up_b
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                y = causal((i, j), _snake(x, a0), w1, b1, pad, g1, dil)
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
            if state is None:
                mx.eval(x)
        x = mx.tanh(causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6))
        mx.eval(x, state or {})
        return x[0, :, 0]
