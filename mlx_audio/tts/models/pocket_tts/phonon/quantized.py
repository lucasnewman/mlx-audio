"""Read the packed projections already restored by the MLX Audio loader."""

from dataclasses import dataclass
from functools import cached_property

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True, eq=False)
class Packed:
    weight: mx.array
    scales: mx.array
    biases: mx.array | None
    mode: str
    bits: int
    group_size: int

    @property
    def shape(self):
        return self.weight.shape[0], self.scales.shape[1] * self.group_size

    @property
    def format(self):
        return self.mode, self.bits, self.group_size

    @classmethod
    def from_layer(cls, layer: nn.QuantizedLinear):
        w, s, b = layer.weight, layer.scales, layer.get("biases")
        bits, group, mode = layer.bits, layer.group_size, layer.mode
        # The kernels bind packed words directly, including mixed-bit layers.
        if not (
            w.ndim == s.ndim == 2
            and w.dtype == mx.uint32
            and s.shape[0] == w.shape[0]
            and s.shape[1] * group * bits == w.shape[1] * 32
        ):
            raise ValueError("Invalid packed projection shape")
        if mode == "affine":
            if (
                bits not in (1, 2, 3, 4, 5, 6, 8)
                or group not in (32, 64, 128)
                or b is None
                or b.shape != s.shape
                or b.dtype != s.dtype
                or s.dtype not in (mx.float32, mx.float16, mx.bfloat16)
            ):
                raise ValueError("Unsupported affine projection")
        elif (
            (mode, bits, group)
            not in (("nvfp4", 4, 16), ("mxfp4", 4, 32), ("mxfp8", 8, 32))
            or s.dtype != mx.uint8
            or b is not None
        ):
            raise ValueError("Unsupported floating-point quantization")
        # Compiled graphs may be replayed by an audio worker. Materialize
        # contiguous views on their owning stream before capturing them.
        words = mx.contiguous(w)
        scales = mx.contiguous(s)
        biases = mx.contiguous(b) if b is not None else None
        mx.eval(words, scales, biases)
        return cls(words, scales, biases, mode, bits, group)

    @classmethod
    def concatenate(cls, matrices):
        """Join compatible output rows without unpacking or requantizing."""

        def rows(field):
            return mx.concatenate([getattr(m, field) for m in matrices])

        first = matrices[0]
        return cls(
            rows("weight"),
            rows("scales"),
            None if first.biases is None else rows("biases"),
            *first.format,
        )

    def matmul(self, x):
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )

    @cached_property
    def decoder_buffer(self):
        """Bind packed codes and group metadata as a single kernel input."""
        return mx.concatenate(
            [self.weight.reshape(-1)] + [mx.view(a, mx.uint32) for a in self.metadata()]
        )

    def metadata(self):
        # Only the small per-group metadata is converted to FP32.
        # E8M0 stores the exponent field of an IEEE single-precision value.
        if self.mode == "affine":
            return [
                x.astype(mx.float32).reshape(-1) for x in (self.scales, self.biases)
            ]
        if self.mode == "nvfp4":
            scales = mx.from_fp8(self.scales, mx.float32)
        else:
            scales = mx.view(self.scales.astype(mx.uint32) << 23, mx.float32)
        pieces = [scales.reshape(-1)]
        if self.mode == "mxfp8":
            pieces.append(mx.from_fp8(mx.arange(256, dtype=mx.uint8), mx.float32))
        return pieces


# Flow reads a single code. Mimi reads aligned pairs from each group.
# The possible widths are 1-6, 8, 10, 12 and 16. Each spans at most two
# bytes, even at a row boundary. The last byte can equal the first.
CODE_READER = """
template <uint Width>
inline uint phonon_codes(const device uint *words, uint index) {
    if (Width == 16)
        return reinterpret_cast<const device ushort*>(words)[index];
    const device uchar *bytes = reinterpret_cast<const device uchar*>(words);
    if (Width == 8) return bytes[index];
    uint bit = index * Width;
    uint code = bytes[bit / 8];
    if (8 % Width != 0)
        code |= uint(bytes[(bit + Width - 1) / 8]) << 8;
    return (code >> (bit % 8)) & ((1u << Width) - 1);
}

template <uint Bits, bool Affine>
inline float phonon_weight(uint code, float scale, float bias, const device float *table) {
    if (Affine) return float(code) * scale + bias;
    if (Bits == 4) {
        // MXFP4 and NVFP4 share the E2M1 codebook.
        constexpr float fp4[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        return ((code & 8) ? -1.f : 1.f) * fp4[code & 7] * scale;
    }
    return table[code] * scale;
}
"""

UNPACK = """
    uint code = phonon_codes<Bits>(packed, row * K + j);
    uint index = (row * K + j) / GroupSize;
    const device float *extra = params + N * K / GroupSize;
    // Keep the FP8 multiply in the original order. Reassociation in
    // the recurrent flow can change later samples at a fixed seed.
    float weight = !Affine && Bits == 8
        ? extra[code] * params[index]
        : phonon_weight<Bits, Affine>(code, params[index], Affine ? extra[index] : 0.f, extra);
    r += z * weight;
"""


# Each SIMD group accumulates a 16x16 tile, keeping scales and offsets
# in registers for a full quantization group without changing the order
# of the floating-point dot products.
PACKED_MATRIX = """
x += request * threadgroups_per_grid.y * 16 * K;
if (Skip) residual += request * threadgroups_per_grid.y * 16 * N;
result += request * threadgroups_per_grid.y * 16 * N;
const device float *scales = reinterpret_cast<const device float*>(packed + N * K * Bits / 32);
const device float *extra = scales + N * K / GroupSize;
// Compute W @ X.T so each lane owns two adjacent codes in a single group.
// Each 8x8 SIMD fragment assigns a horizontal pair to each of 32 lanes.
uint i = (lane / 16) * 4 + (lane / 2) % 4;
uint j = (lane / 8) % 2 * 4 + (lane % 2) * 2;
uint col = group.x * 16 + i, row = group.y * 16;
simdgroup_float8x8 acc[2][2];
#pragma unroll
for (uint p = 0; p < 2; ++p) {
    #pragma unroll
    for (uint m = 0; m < 2; ++m)
        acc[p][m] = simdgroup_float8x8(0.f);
}
for (uint k = 0; k < K; k += GroupSize) {
    float s[2], b[2];
    #pragma unroll
    for (uint p = 0; p < 2; ++p) {
        uint index = ((col + p * 8) * K + k) / GroupSize;
        s[p] = scales[index];
        b[p] = Affine ? extra[index] : 0.f;
    }
    #pragma unroll 4
    for (uint u = 0; u < GroupSize; u += 8) {
        simdgroup_float8x8 a[2];
        #pragma unroll
        for (uint p = 0; p < 2; ++p) {
            uint at = (col + p * 8) * K + k + u + j;
            uint pair = phonon_codes<2 * Bits>(packed, at / 2);
            uint lo = pair & ((1u << Bits) - 1);
            a[p].thread_elements()[0] = phonon_weight<Bits, Affine>(lo, s[p], b[p], extra);
            a[p].thread_elements()[1] = phonon_weight<Bits, Affine>(pair >> Bits, s[p], b[p], extra);
        }
        #pragma unroll
        for (uint m = 0; m < 2; ++m) {
            simdgroup_float8x8 v;
            simdgroup_load(v, x + (row + m * 8) * K + k + u, K, ulong2(0), true);
            #pragma unroll
            for (uint p = 0; p < 2; ++p)
                simdgroup_multiply_accumulate(acc[p][m], a[p], v, acc[p][m]);
        }
    }
}
// Transpose back on store and fuse the output operations.
#pragma unroll
for (uint p = 0; p < 2; ++p) {
    uint dst = col + p * 8;
    float factor = Scaled ? mult[dst] : 1.f;
    #pragma unroll
    for (uint m = 0; m < 2; ++m) {
        #pragma unroll
        for (uint u = 0; u < 2; ++u) {
            uint index = (row + m * 8 + j + u) * N + dst;
            float v = acc[p][m].thread_elements()[u] * factor;
            if (Act) v = phonon_gelu(v);
            if (Skip) v += residual[index];
            result[index] = v;
        }
    }
}
"""
