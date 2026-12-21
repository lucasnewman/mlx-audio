"""Functional Metal primitives for Phonon. Each write targets a fresh MLX output."""

import functools
import math
from contextvars import ContextVar

import mlx.core as mx
import mlx.nn as nn

from .quantized import CODE_READER, PACKED_MATRIX, UNPACK, Packed

_HEADER = """
#include <metal_simdgroup_matrix>
inline float phonon_gelu(float x) {
    // Abramowitz and Stegun 7.1.28, evaluated on |x|/sqrt(2).
    float z = abs(x) * 0.70710678118f;
    float q =
        1 + z * (0.0705230784f +
                 z * (0.0422820123f +
                      z * (0.0092705272f +
                           z * (0.0001520143f + z * (0.0002765672f + z * 0.0000430638f)))));
    q = 1 / q;
    q *= q;
    q *= q;
    q *= q;
    q *= q;
    return x * (x < 0 ? q * 0.5f : 1 - q * 0.5f);
}
"""
_INDEX = """
uint2 group = threadgroup_position_in_grid.xy;
uint request = threadgroup_position_in_grid.z;
uint t = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
"""


@functools.lru_cache(None)
def _kernel(name, inputs, outputs, source):
    return mx.fast.metal_kernel(
        name="phonon_" + name,
        input_names=inputs,
        output_names=outputs,
        header=_HEADER
        + (_ACCUMULATE if name == "step" else "")
        + (CODE_READER if name in ("packed_matrix", "project_packed") else ""),
        source=_INDEX + source,
        # Only the prompt reads potentially broadcast or sliced speaker KV
        # through explicit strides. Decoder rows use contiguous storage.
        ensure_row_contiguous=name != "prompt",
        compile_options={"math_mode": "safe" if name == "prompt" else "fast"},
    )


# Only the compiler thread evaluates individual dispatches. Normal graph
# tracing must leave all outputs lazy.
_warmup = ContextVar("phonon_warmup", default=None)


def call(name, source, groups, threads, inputs, outputs, *, batch=(), **constants):
    # Every request uses the same program. A single input uses grid z = 1,
    # so its row offset is zero. Keep the caller's leading dimensions.
    size = math.prod(batch)
    fn = _kernel(name, tuple(inputs), tuple(outputs), source)
    result = fn(
        inputs=list(inputs.values()),
        template=list(constants.items()),
        grid=(threads * groups[0], groups[1], size),
        threadgroup=(threads, 1, 1),
        output_shapes=[batch + shape for shape in outputs.values()],
        output_dtypes=[mx.float32] * len(outputs),
    )
    warmup = _warmup.get()
    if warmup is not None:
        warmup((fn, tuple(constants.items())), result)
    return result


# Rotate pairs and pack K and V directly into the flow decoder layout.
# Match the separate FP32 multiplies and adds in apply_rope. Contracting
# them here can change the autoregressive trajectory even at a fixed seed.
_PROMPT = """
{
    #pragma clang fp contract(off)
    uint row = group.y, j = 2 * t;
    uint width = qkv_shape[2] / 3;
    uint offset = keys_shape[2];
    qkv += request * qkv_shape[1] * 3 * width;
    keys += request * keys_strides[0];
    values += request * values_strides[0];
    query += request * qkv_shape[1] * width;
    packed += request * threadgroups_per_grid.y * 2 * width;
    uint slot = row * 2 * width + j;
    if (row < offset) {
        uint head = j / 64;
        uint a = head * keys_strides[1] + row * keys_strides[2] + j % 64;
        uint b = head * values_strides[1] + row * values_strides[2] + j % 64;
        packed[slot] = keys[a];
        packed[slot + 1] = keys[a + 1];
        packed[slot + width] = values[b];
        packed[slot + width + 1] = values[b + 1];
    } else if (row < offset + qkv_shape[1]) {
        uint angle = row * 64 + j % 64;
        float c = angles[angle], s = angles[angle + 1];
        uint i = (row - offset) * width * 3 + j;
        uint a = (row - offset) * width + j;
        query[a] = qkv[i] * c - qkv[i + 1] * s;
        query[a + 1] = qkv[i] * s + qkv[i + 1] * c;
        packed[slot] = qkv[i + width] * c - qkv[i + width + 1] * s;
        packed[slot + 1] = qkv[i + width] * s + qkv[i + width + 1] * c;
        packed[slot + width] = qkv[i + 2 * width];
        packed[slot + width + 1] = qkv[i + 2 * width + 1];
    } else {
        packed[slot] = packed[slot + 1] = 0;
        packed[slot + width] = packed[slot + width + 1] = 0;
    }
}
"""


def prompt_angles(length):
    freqs = mx.exp(mx.arange(32, dtype=mx.float32) * (-math.log(10000) / 32))
    angles = mx.arange(length, dtype=mx.float32)[:, None] * freqs[None, :]
    return mx.stack([mx.cos(angles), mx.sin(angles)], axis=-1)


def pack_prompt(qkv, angles, prefix, capacity):
    size, n, width = qkv.shape[0], qkv.shape[1], qkv.shape[2] // 3
    keys, values = prefix
    return call(
        "prompt",
        _PROMPT,
        (1, capacity),
        width // 2,
        dict(qkv=mx.contiguous(qkv), angles=angles, keys=keys, values=values),
        dict(query=(n, width // 64, 64), packed=(capacity, 2 * width)),
        batch=(size,),
    )


# One SIMD group per output. Fold layer normalization, modulation and the
# residual into each projection. The control array is [frame, prompt, stop,
# tail, threshold]. Only the flow head advances the frame counter.
_MV = """
x += request * InputWidth;
ctl += request * 5;
result += request * N;
uint row = group.x * 2 + t / 32;
if (row >= N || ctl[0] >= ctl[2]) return;
constexpr int L = K / 32;
uint base = Noise ? uint(ctl[0]) * 32 : 0;
float v[L];
float sum = 0, sq = 0;
#pragma unroll
for (int i = 0; i < L; ++i) {
    v[i] = x[base + 32 * i + lane];
    if (Norm) {
        sum += v[i];
        sq += v[i] * v[i];
    }
}
float mean = 0, inv = 0;
if (Norm) {
    mean = simd_sum(sum) / K;
    inv = rsqrt(max(simd_sum(sq) / K - mean * mean, 0.f) + (Ada ? 1e-6f : 1e-5f));
}
float r = 0;
#pragma unroll
for (int i = 0; i < L; ++i) {
    uint j = 32 * i + lane;
    float z = v[i];
    if (Norm) {
        z = (z - mean) * inv;
        z = z * params[Meta + j] + params[Meta + K + j];
        if (Ada) z = z * (1 + modulation[K + j]) + modulation[j];
    }
    // ACCUMULATE
}
r = simd_sum(r);
if (lane == 0) {
    if (Bias) r += params[Meta + (Norm ? 2 * K : 0) + row];
    if (Act == 1) r = phonon_gelu(r);
    if (Act == 2 && row < 192) r = r / (1 + fast::exp(-r));
    if (Gate) r *= modulation[row];
    if (Skip) r += residual[row];
    result[row] = r;
}
"""


def join_linear(weights, biases, norm=None, activation=0):
    """Combine the conditioning/EOS or modulation rows when formats agree."""
    formats = {m.format if isinstance(m, Packed) else None for m in weights}
    if len(formats) == 1:
        w = (
            Packed.concatenate(weights)
            if isinstance(weights[0], Packed)
            else mx.concatenate(weights)
        )
        return Linear(w, mx.concatenate(biases), norm=norm, activation=activation)
    # A mixed-precision checkpoint can leave only the EOS row dense.
    # The conditioner's SiLU excludes that final row.
    parts = [
        Linear(w, b, norm=norm, activation=activation if i == 0 else 0)
        for i, (w, b) in enumerate(zip(weights, biases))
    ]

    def project(x, ctl):
        return mx.concatenate([part(x, ctl) for part in parts], axis=-1)

    return project


class Linear:
    """Fuse normalization, projection and residuals for one flow step."""

    def __init__(self, w, bias=None, norm=None, activation=0):
        self.n, self.k = w.shape
        if self.k % 32:
            raise ValueError("Flow projections require an input width divisible by 32")
        self.norm = norm is not None
        self.bias = bias is not None
        self.activation = activation
        self.packed = None
        self.options = {}
        if isinstance(w, Packed):
            self.options = dict(
                Bits=w.bits, GroupSize=w.group_size, Affine=w.mode == "affine"
            )
            self.kernel = "project_packed"
            self.source = """
                const device uint *packed = reinterpret_cast<const device uint*>(
                    params + Meta + (Norm ? 2 * K : 0) + (Bias ? N : 0));
            """ + _MV.replace("// ACCUMULATE", UNPACK)
            pieces = w.metadata()
        elif w.dtype == mx.bfloat16:
            self.kernel = "project_bf16"
            self.source = """
                const device ushort *codes = reinterpret_cast<const device ushort*>(params);
            """ + _MV.replace(
                "// ACCUMULATE",
                "r += z * as_type<float>(uint(codes[row * K + j]) << 16);",
            )
            # One FP32 binding for the untouched BF16 bits and FP32 metadata.
            pieces = [mx.view(mx.contiguous(w), mx.float32).reshape(-1)]
        else:
            self.kernel = "project32slim"
            self.source = _MV.replace("// ACCUMULATE", "r += z * params[row * K + j];")
            pieces = [mx.contiguous(w).reshape(-1)]
        self.meta = sum(x.size for x in pieces)
        if norm is not None:
            pieces.extend(norm)
        if bias is not None:
            pieces.append(bias)
        if isinstance(w, Packed):
            # One binding per projection. Bitcast the packed words, including
            # any NaN bit patterns, without converting them to floating point.
            pieces.append(mx.view(w.weight, mx.float32).reshape(-1))
        self.params = mx.concatenate(pieces)
        mx.async_eval(self.params)
        if isinstance(w, Packed):
            words = self.params[-w.weight.size :]
            self.packed = mx.view(words, mx.uint32).reshape(w.weight.shape)

    def __call__(self, x, ctl, skip=None, mod=None, offset=0, noise=False):
        # Bind only the optional buffers used by this variant.
        inputs = dict(x=x, params=self.params, ctl=ctl)
        source = self.source
        if noise:
            source = source.replace("InputWidth", "x_strides[0]")
        if skip is not None:
            inputs["residual"] = skip
            source = "residual += request * N;\n" + source
        else:
            source = source.replace("residual[", "x[")
        if mod is not None:
            width = 2 * self.k if self.norm else self.n
            inputs["modulation"] = mod[..., offset : offset + width]
            source = "modulation += request * (Ada ? 2 * K : N);\n" + source
        else:
            source = source.replace("modulation[", "x[")
        return call(
            self.kernel,
            source,
            ((self.n + 1) // 2, 1),
            64,
            inputs,
            dict(result=(self.n,)),
            batch=ctl.shape[:-1],
            InputWidth=x.shape[-1],
            K=self.k,
            N=self.n,
            Norm=self.norm,
            Bias=self.bias,
            Act=self.activation,
            Noise=noise,
            Skip=skip is not None,
            Ada=mod is not None and self.norm,
            Gate=mod is not None and not self.norm,
            Meta=self.meta,
            **self.options,
        )[0]


# One threadgroup per 64-channel head. The 16 SIMD groups compute partial
# softmax statistics over disjoint keys, copying only the active KV prefix.
# The step at pos uses the new projection and never reads an unwritten row.
_ACCUMULATE = """
inline void phonon_accumulate(float2 q, float2 k, float2 v, thread float &hi,
                              thread float &mass, thread float2 &total) {
    float d = simd_sum(dot(q, k));
    float next = max(hi, d), f = fast::exp(hi - next), g = fast::exp(d - next);
    total = total * f + v * g;
    mass = mass * f + g;
    hi = next;
}
"""

_STEP = """
qkv += request * 3 * Width;
ctl += request * 5;
att += request * Width;
updated += request * cache_strides[0];
cache += request * cache_strides[0];
if (ctl[0] >= ctl[2]) return;
uint pos = uint(ctl[0] + ctl[1]);
uint h = group.x, split = t / 32;
threadgroup float part[16 * 66];
uint j = h * 64 + 2 * lane;
float angle = float(pos) * fast::exp(-0.28782313662f * float(lane));
float c = fast::cos(angle), sn = fast::sin(angle);
float2 q = float2(qkv[j] * c - qkv[j + 1] * sn, qkv[j] * sn + qkv[j + 1] * c) * 0.125f;
float hi = -1.e30f, mass = 0;
float2 total = 0;
// Keep the cached rows branch-free. Only one SIMD group visits the new
// position, after its last cached row, preserving the softmax order.
const device float2 *src = reinterpret_cast<const device float2 *>(cache);
device float2 *dst = reinterpret_cast<device float2 *>(updated);
for (uint i = split; i < pos; i += 16) {
    uint at = i * Width + j / 2;
    float2 k = src[at], v = src[at + Width / 2];
    dst[at] = k;
    dst[at + Width / 2] = v;
    phonon_accumulate(q, k, v, hi, mass, total);
}
if (split == pos % 16) {
    uint at = pos * Width + j / 2;
    float2 k = float2(qkv[j + Width] * c - qkv[j + Width + 1] * sn,
                      qkv[j + Width] * sn + qkv[j + Width + 1] * c);
    float2 v = float2(qkv[j + 2 * Width], qkv[j + 2 * Width + 1]);
    dst[at] = k;
    dst[at + Width / 2] = v;
    phonon_accumulate(q, k, v, hi, mass, total);
}
part[66 * split + lane * 2] = total.x;
part[66 * split + lane * 2 + 1] = total.y;
if (!lane) {
    part[66 * split + 64] = hi;
    part[66 * split + 65] = mass;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (split < 2) {
    float hi2 = -1.e30f;
#pragma unroll
    for (uint i = 0; i < 16; ++i)
        hi2 = max(hi2, part[66 * i + 64]);
    float result = 0;
    float sum = 0;
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
        float f = fast::exp(part[66 * i + 64] - hi2);
        result += f * part[66 * i + t];
        sum += f * part[66 * i + 65];
    }
    att[h * 64 + t] = result / sum;
}
"""


def step(qkv, cache, ctl):
    width = qkv.shape[-1] // 3
    return call(
        "step",
        _STEP,
        (width // 64, 1),
        512,
        dict(qkv=qkv, cache=cache, ctl=ctl),
        dict(att=(width,), updated=cache.shape[-2:]),
        batch=ctl.shape[:-1],
        Width=width,
    )


# stop is exclusive. A later positive EOS cannot extend an existing tail.
_EMIT = """
noise += request * noise_strides[0];
delta += request * 32;
condition += request * 193;
ctl += request * 5;
raw += request * 32;
latent += request * 32;
nextctl += request * 5;
float stop = ctl[2];
bool active = ctl[0] < stop;
float z = active ? delta[t] : 0.f;
if (active && !Direct) z += noise[uint(ctl[0]) * 32 + t];
raw[t] = z;
latent[t] = active ? z * stats[t] + stats[32 + t] : 0.f;
if (!t) {
    if (active && condition[192] > ctl[4]) stop = min(stop, ctl[0] + ctl[3]);
    nextctl[0] = ctl[0] + 1;
    nextctl[1] = ctl[1];
    nextctl[2] = stop;
    nextctl[3] = ctl[3];
    nextctl[4] = ctl[4];
}
"""


def emit(delta, noise, condition, stats, ctl, *, direct=False):
    return call(
        "emit",
        _EMIT,
        (1, 1),
        32,
        dict(delta=delta, noise=noise, condition=condition, stats=stats, ctl=ctl),
        dict(raw=(32,), latent=(32,), nextctl=(5,)),
        batch=ctl.shape[:-1],
        Direct=direct,
    )


_NORMALIZE = """
x += request * threadgroups_per_grid.y * K;
result += request * threadgroups_per_grid.y * K;
uint row = group.y;
float sum = 0, sq = 0;
for (uint i = lane; i < K; i += 32) {
    float v = x[row * K + i];
    sum += v;
    sq += v * v;
}
float mean = simd_sum(sum) / K;
float inv = rsqrt(max(0.f, simd_sum(sq) / K - mean * mean) + 1e-5f);
for (uint i = lane; i < K; i += 32) {
    float v = (x[row * K + i] - mean) * inv;
    result[row * K + i] = v * params[i] + params[K + i];
}
"""


def normalize(x, params):
    return call(
        "normalize",
        _NORMALIZE,
        (1, x.shape[-2]),
        32,
        dict(x=x, params=params),
        dict(result=x.shape[-2:]),
        batch=x.shape[:-2],
        K=x.shape[-1],
    )[0]


# Each SIMD group computes a 16x16 tile. A row stride smaller than K
# turns the same projection into a causal convolution over adjacent rows.
_MATRIX = """
uint elements = threadgroups_per_grid.y * 16 * Phases * N;
x += request * ((threadgroups_per_grid.y * 16 - 1) * Stride + K);
if (Skip) residual += request * elements;
if (History) history += request * History * N;
result += request * (History * N + elements);
// Prefix the activation with the next convolution's left context. Only
// the first phase of the first row tile copies these one or two rows.
if (History && !group.y && group.x < N / 16) {
    for (uint j = lane; j < History * 16; j += 32) {
        uint at = (j / 16) * N + group.x * 16 + j % 16;
        result[at] = history[at];
    }
}
uint phase = group.x / (N / 16), col = (group.x * 16) % N, row = group.y * 16;
const device float *inputTile = x + row * Stride;
const device float *weight = w + (phase * N + col) * K;
simdgroup_float8x8 c00(0.f), c01(0.f), c10(0.f), c11(0.f);
for (uint k = 0; k < K; k += 8) {
    simdgroup_float8x8 l0, l1, r0, r1;
    simdgroup_load(l0, inputTile + k, Stride);
    simdgroup_load(l1, inputTile + k + 8 * Stride, Stride);
    simdgroup_load(r0, weight + k, K, ulong2(0), true);
    simdgroup_load(r1, weight + k + 8 * K, K, ulong2(0), true);
    simdgroup_multiply_accumulate(c00, l0, r0, c00);
    simdgroup_multiply_accumulate(c01, l0, r1, c01);
    simdgroup_multiply_accumulate(c10, l1, r0, c10);
    simdgroup_multiply_accumulate(c11, l1, r1, c11);
}
threadgroup float tile[256];
simdgroup_store(c00, tile, 16);
simdgroup_store(c01, tile + 8, 16);
simdgroup_store(c10, tile + 128, 16);
simdgroup_store(c11, tile + 136, 16);
simdgroup_barrier(mem_flags::mem_threadgroup);
uint j = col + lane % 16;
float bias = Bias ? b[j] : 0, scale = Scaled ? mult[j] : 1;
for (uint i = lane / 16; i < 16; i += 2) {
    uint o = ((row + i) * Phases + phase) * N + j;
    float v = tile[16 * i + lane % 16] * scale + bias;
    if (Act == 1) v = phonon_gelu(v);
    if (Skip) v += residual[o];
    result[History * N + o] = (Act == 2 && v < 0) ? fast::exp(v) - 1 : v;
    // RESIDUAL
}
"""


def matrix(x, w, skip=None, scale=None, bias=None, act=0, keep=False, history=None):
    if isinstance(w, Packed):
        # Only transformer projections in Mimi are packed. The causal
        # convolutions continue to use their dense, overlapping tiles.
        assert not keep and history is None and bias is None and act in (0, 1)
        return _packed_matrix(x, w, skip, scale, act)
    return _dense_matrix(x, w, skip, scale, bias, act, keep, history)


def _packed_matrix(x, w, skip, scale, act):
    n, k = w.shape
    if (
        x.ndim in (2, 3)
        and x.dtype == mx.float32
        and x.shape[-1] == k
        and x.shape[-2] > 0
        and x.shape[-2] % 16 == 0
        and n % 16 == 0
        and (scale is None or scale.shape == (n,))
        and (skip is None or skip.shape == x.shape[:-1] + (n,))
    ):
        return call(
            "packed_matrix",
            PACKED_MATRIX,
            (n // 16, x.shape[-2] // 16),
            32,
            dict(
                x=x,
                packed=w.decoder_buffer,
                mult=x if scale is None else scale,
                residual=x if skip is None else skip,
            ),
            dict(result=(x.shape[-2], n)),
            batch=x.shape[:-2],
            N=n,
            K=k,
            Bits=w.bits,
            GroupSize=w.group_size,
            Affine=w.mode == "affine",
            Scaled=scale is not None,
            Skip=skip is not None,
            Act=act,
        )
    y = w.matmul(x)
    if scale is not None:
        y = y * scale
    if act == 1:
        y = nn.gelu(y)
    if skip is not None:
        y = y + skip
    return [y]


def _dense_matrix(x, w, skip, scale, bias, act, keep, history):
    n, k = w.shape[-2:]
    phases = w.shape[0] if w.ndim == 3 else 1
    stride = x.shape[-1]
    rows = x.shape[-2] + 1 - k // stride
    assert rows % 16 == 0 and rows > 0 and n % 16 == 0 and k % stride == 0
    shape = (rows * phases, n)
    left = 0 if history is None else history.shape[-2]
    assert history is None or history.shape == x.shape[:-2] + (left, n)
    outputs = dict(result=(left + shape[0], n))
    code = _MATRIX
    if keep:
        outputs["original"] = shape
        code = code.replace("// RESIDUAL", "original[request * elements + o] = v;")
    return call(
        "transpose_conv" if keep else "matrix",
        code,
        (n // 16 * phases, rows // 16),
        32,
        dict(
            x=x,
            w=w,
            b=x if bias is None else bias,
            mult=x if scale is None else scale,
            residual=x if skip is None else skip,
            history=x if history is None else history,
        ),
        outputs,
        batch=x.shape[:-2],
        History=left,
        K=k,
        N=n,
        Stride=stride,
        Phases=phases,
        Act=act,
        Bias=bias is not None,
        Scaled=scale is not None,
        Skip=skip is not None,
    )


# With no history, the whole 16-row causal window fits in threadgroup
# memory. Each of the two heads owns one group. Write the same right-aligned
# cache as window() so the next packet can use the regular rolling window.
_INITIAL_ATTENTION = """
x += request * 16 * 128;
att += request * 16 * 128;
kv += request * 256 * 256;
if (group.x >= 2) {
    // All 240 unused rows of the 256-row cache.
    kv[(group.x - 2) * 512 + t] = 0;
    return;
}
uint head = group.x * 64, simd = t / 32;
threadgroup float input[16 * 128], qkv[16 * 192];
float sum = 0, sq = 0;
for (uint j = lane; j < 128; j += 32) {
    float a = x[simd * 128 + j];
    sum += a;
    sq += a * a;
}
float mean = simd_sum(sum) / 128;
float inv = rsqrt(max(0.f, simd_sum(sq) / 128 - mean * mean) + 1e-5f);
for (uint j = lane; j < 128; j += 32) {
    uint i = simd * 128 + j;
    input[i] = (x[i] - mean) * inv * norm[j] + norm[128 + j];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Project the 64 columns of Q, K and V belonging to this head.
for (uint tile = simd; tile < 48; tile += 16) {
    uint row = tile / 24 * 8, col = tile % 24 * 8;
    uint channel = col / 64 * 128 + head + col % 64;
    simdgroup_float8x8 z(0.f);
    for (uint j = 0; j < 128; j += 8) {
        simdgroup_float8x8 a, b;
        simdgroup_load(a, input + row * 128 + j, 128);
        simdgroup_load(b, w + channel * 128 + j, 128, ulong2(0), true);
        simdgroup_multiply_accumulate(z, a, b, z);
    }
    simdgroup_store(z, qkv + row * 192 + col, 192);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint at = simd * 192 + lane * 2;
float angle = float(simd) * fast::exp(-0.28782313662f * float(lane));
float c = fast::cos(angle), s = fast::sin(angle);
float q = qkv[at], r = qkv[at + 1], k = qkv[at + 64], l = qkv[at + 65];
qkv[at] = q * c - r * s;
qkv[at + 1] = q * s + r * c;
qkv[at + 64] = k * c - l * s;
qkv[at + 65] = k * s + l * c;
uint slot = (240 + simd) * 256 + head + lane * 2;
kv[slot] = qkv[at + 64];
kv[slot + 1] = qkv[at + 65];
kv[slot + 128] = qkv[at + 128];
kv[slot + 129] = qkv[at + 129];
threadgroup_barrier(mem_flags::mem_threadgroup);

// Reuse the normalization buffer for the 16 x 16 attention matrix.
threadgroup float *scores = input;
if (simd < 4) {
    uint row = simd / 2 * 8, col = simd % 2 * 8;
    simdgroup_float8x8 dot(0.f);
    for (uint j = 0; j < 64; j += 8) {
        simdgroup_float8x8 a, b;
        simdgroup_load(a, qkv + row * 192 + j, 192);
        simdgroup_load(b, qkv + col * 192 + 64 + j, 192, ulong2(0), true);
        simdgroup_multiply_accumulate(dot, a, b, dot);
    }
    simdgroup_store(dot, scores + row * 16 + col, 16);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float score = lane <= simd ? scores[simd * 16 + lane] * 0.125f : -1.e30f;
float z = fast::exp(score - simd_max(score));
float scale = 1 / simd_sum(z);
if (lane < 16) scores[simd * 16 + lane] = z * scale;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint row = simd / 8 * 8, col = simd % 8 * 8;
simdgroup_float8x8 val(0.f);
for (uint j = 0; j < 16; j += 8) {
    simdgroup_float8x8 a, b;
    simdgroup_load(a, scores + row * 16 + j, 16);
    simdgroup_load(b, qkv + 128 + j * 192 + col, 192);
    simdgroup_multiply_accumulate(val, a, b, val);
}
simdgroup_store(val, att + row * 128 + head + col, 128);
"""


def initial_attention(x, weight, norm):
    assert x.shape[-2:] == (16, 128)
    return call(
        "initial_attention",
        _INITIAL_ATTENTION,
        (2 + 240 * 256 // 512, 1),
        512,
        dict(x=x, w=weight, norm=norm),
        dict(att=x.shape[-2:], kv=(256, 256)),
        batch=x.shape[:-2],
    )


# The output projection and feed-forward network operate independently on
# each row. Keep eight rows in one group, including the 384-wide GELU
# activations. Only the residual after the second projection leaves the GPU
# threadgroup. This tile works for both single packets and full blocks.
_CODEC_FFN = """
uint elements = threadgroups_per_grid.x * 8 * 128;
x += request * elements;
att += request * elements;
result += request * elements;
uint simd = t / 32, row = group.x * 8, col = simd * 8;
threadgroup float tile[8 * 128], hidden[8 * 384];
simdgroup_float8x8 projected(0.f);
for (uint j = 0; j < 128; j += 8) {
    simdgroup_float8x8 a, b;
    simdgroup_load(a, att + row * 128 + j, 128);
    simdgroup_load(b, proj + col * 128 + j, 128, ulong2(0), true);
    simdgroup_multiply_accumulate(projected, a, b, projected);
}
simdgroup_store(projected, tile + col, 128);
threadgroup_barrier(mem_flags::mem_threadgroup);
float residual[4];
if (simd < 8) {
    float sum = 0, sq = 0;
    for (uint j = 0; j < 4; ++j) {
        uint channel = j * 32 + lane, i = simd * 128 + channel;
        float a = tile[i] * scale1[channel] + x[row * 128 + i];
        residual[j] = a;
        sum += a;
        sq += a * a;
    }
    float mean = simd_sum(sum) / 128;
    float inv = rsqrt(max(0.f, simd_sum(sq) / 128 - mean * mean) + 1e-5f);
    for (uint j = 0; j < 4; ++j) {
        uint i = j * 32 + lane;
        tile[simd * 128 + i] = (residual[j] - mean) * inv * norm[i] + norm[128 + i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = col; i < 384; i += 128) {
    simdgroup_float8x8 z(0.f);
    for (uint j = 0; j < 128; j += 8) {
        simdgroup_float8x8 a, b;
        simdgroup_load(a, tile + j, 128);
        simdgroup_load(b, up + i * 128 + j, 128, ulong2(0), true);
        simdgroup_multiply_accumulate(z, a, b, z);
    }
    simdgroup_store(z, hidden + i, 384);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint j = t; j < 8 * 384; j += 512) hidden[j] = phonon_gelu(hidden[j]);
threadgroup_barrier(mem_flags::mem_threadgroup);
simdgroup_float8x8 z(0.f);
for (uint j = 0; j < 384; j += 8) {
    simdgroup_float8x8 a, b;
    simdgroup_load(a, hidden + j, 384);
    simdgroup_load(b, down + col * 384 + j, 384, ulong2(0), true);
    simdgroup_multiply_accumulate(z, a, b, z);
}
simdgroup_store(z, tile + col, 128);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd < 8) {
    for (uint j = 0; j < 4; ++j) {
        uint channel = j * 32 + lane, i = simd * 128 + channel;
        result[row * 128 + i] = tile[i] * scale2[channel] + residual[j];
    }
}
"""


def codec_ffn(x, att, proj, up, down, norm, scales):
    assert x.shape[-2] % 8 == 0 and x.shape[-1] == 128
    return call(
        "codec_ffn",
        _CODEC_FFN,
        (x.shape[-2] // 8, 1),
        512,
        dict(
            x=x,
            att=att,
            proj=proj,
            up=up,
            down=down,
            norm=norm,
            scale1=scales[0],
            scale2=scales[1],
        ),
        dict(result=x.shape[-2:]),
        batch=x.shape[:-2],
    )[0]


_ROTATE = """
qkv += request * (threadgroups_per_grid.y - 256) * 3 * D;
previous += request * 256 * 2 * D;
ctl += request * 5;
query += request * (threadgroups_per_grid.y - 256) * D;
combined += request * threadgroups_per_grid.y * 2 * D;
uint row = group.y, j = group.x * 64 + 2 * lane;
uint slot = row * 2 * D + j;
if (row < 256) {
    combined[slot] = previous[slot];
    combined[slot + 1] = previous[slot + 1];
    combined[slot + D] = previous[slot + D];
    combined[slot + D + 1] = previous[slot + D + 1];
    return;
}
row -= 256;
uint pos = uint(ctl[0]) * 16 + row;
float angle = float(pos) * fast::exp(-0.28782313662f * float(lane));
float c = fast::cos(angle), sn = fast::sin(angle);
const device float *in = qkv + row * D * 3 + j;
float q = in[0], r = in[1], k = in[D], l = in[D + 1];
query[row * D + j] = q * c - r * sn;
query[row * D + j + 1] = q * sn + r * c;
combined[slot] = k * c - l * sn;
combined[slot + 1] = k * sn + l * c;
combined[slot + D] = in[2 * D];
combined[slot + D + 1] = in[2 * D + 1];
"""


def rotate(qkv, prev, ctl):
    rows = qkv.shape[-2]
    dim = qkv.shape[-1] // 3
    total = rows + 256
    return call(
        "rotate",
        _ROTATE,
        (dim // 64, total),
        32,
        dict(qkv=qkv, previous=prev, ctl=ctl),
        dict(query=(rows, dim), combined=(total, 2 * dim)),
        batch=qkv.shape[:-2],
        D=dim,
    )


# Codec attention uses 8-row query tiles over aligned 264-row key windows.
# The oldest 256 rows precede the current block, avoiding a mutable ring.
# Keep the 8 x 264 score tile in one threadgroup through softmax and
# value projection. No score or probability matrix crosses a kernel boundary.
_WINDOW = """
query += request * threadgroups_per_grid.y * 8 * 128;
cache += request * (threadgroups_per_grid.y * 8 + 256) * 256;
ctl += request * 5;
att += request * threadgroups_per_grid.y * 8 * 128;
uint head = group.x * 64, row = t / 32;
threadgroup float scores[8 * 264];
const device float *q = query + group.y * 8 * 128 + head;
const device float *kv = cache + group.y * 8 * 256 + head;
for (uint tile = row; tile < 33; tile += 8) {
    simdgroup_float8x8 c(0.f);
    for (uint j = 0; j < 64; j += 8) {
        simdgroup_float8x8 l, r;
        simdgroup_load(l, q + j, 128);
        simdgroup_load(r, kv + tile * 8 * 256 + j, 256, ulong2(0), true);
        simdgroup_multiply_accumulate(c, l, r, c);
    }
    simdgroup_store(c, scores + tile * 8, 264);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint pos = uint(ctl[0]) * 16 + group.y * 8 + row;
uint start = row * 264;
float z[9], largest = -1.e30f;
#pragma unroll
for (int i = 0; i < 9; ++i) {
    uint j = i * 32 + lane;
    uint delta = 256 + row - j;
    z[i] = delta < 250 && delta <= pos ? scores[start + j] * 0.125f : -1.e30f;
    largest = max(largest, z[i]);
}
largest = simd_max(largest);
float sum = 0;
#pragma unroll
for (int i = 0; i < 9; ++i) {
    z[i] = fast::exp(z[i] - largest);
    sum += z[i];
}
float inv = 1 / simd_sum(sum);
#pragma unroll
for (int i = 0; i < 9; ++i)
    if (i < 8 || lane < 8) scores[start + i * 32 + lane] = z[i] * inv;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint col = row * 8;
simdgroup_float8x8 c(0.f);
for (int j = 0; j < 264; j += 8) {
    simdgroup_float8x8 l, r;
    simdgroup_load(l, scores + j, 264);
    simdgroup_load(r, kv + j * 256 + 128 + col, 256);
    simdgroup_multiply_accumulate(c, l, r, c);
}
simdgroup_store(c, att + group.y * 8 * 128 + head + col, 128);
"""


def window(qkv, cache, ctl):
    rows = qkv.shape[-2]
    q, kv = rotate(qkv, cache, ctl)
    att = call(
        "window",
        _WINDOW,
        (2, rows // 8),
        256,
        dict(query=q, cache=kv, ctl=ctl),
        dict(att=(rows, 128)),
        batch=qkv.shape[:-2],
    )[0]
    return att, kv[..., -256:, :]


# One latent produces 16 codec rows. Each uses the overlapping taps from
# the previous and current latent, including across block boundaries.
_UPSAMPLE = """
x += request * (threadgroups_per_grid.y / 16 + 1) * 32;
result += request * threadgroups_per_grid.y * 128;
uint phase = group.y % 16, j = group.x * 4 + t / 32;
uint src = 32 * (group.y / 16) + lane;
uint at = (phase * 128 + j) * 64 + lane;
float v = simd_sum(x[src] * weights[at] + x[src + 32] * weights[at + 32]);
if (!lane) result[group.y * 128 + j] = v;
"""


def upsample(latents, weights):
    rows = (len(latents) - 1) * 16
    return call(
        "upsample",
        _UPSAMPLE,
        (32, rows),
        128,
        dict(x=mx.concatenate(latents, axis=-1), weights=weights),
        dict(result=(rows, 128)),
        batch=latents[0].shape[:-1],
    )[0]


_WAVE = """
x += request * (threadgroups_per_grid.y * 128 + 2) * 32;
pcm += request * threadgroups_per_grid.y * 128;
uint row = group.y * 128 + t;
float v = params[96];
for (uint j = 0; j < 96; ++j)
    v += x[32 * row + j] * params[j];
pcm[row] = v;
"""


def waveform(x, params):
    rows = x.shape[-2] - 2
    return call(
        "waveform",
        _WAVE,
        (1, rows // 128),
        128,
        dict(x=x, params=params),
        dict(pcm=(rows // 1920, 1920)),
        batch=x.shape[:-2],
    )[0]


# Threefry2x32-20, evaluated on the two counter pairs used by
# mx.random.split(key, 2). Each new key depends on its predecessor.
# Issue the whole chain once, then use MLX's own normal sampler.
@functools.lru_cache(None)
def _split_kernel():
    return mx.fast.metal_kernel(
        name="phonon_frame_keys",
        input_names=["key"],
        output_names=["subs", "last"],
        source="""
        uint a = key[0], b = key[1];
        constexpr uint r[8] = {13, 15, 26, 6, 17, 29, 16, 24};
        for (int frame = 0; frame < Count; ++frame) {
            uint sched[3] = {a, b, a ^ b ^ 0x1BD11BDAu};
            uint2 x = uint2(a, a + 1);
            uint2 y = uint2(b + 2, b + 3);
            #pragma unroll
            for (uint j = 0; j < 20; ++j) {
                x += y;
                y = rotate(y, uint2(r[j % 8])) ^ x;
                if (j % 4 == 3) {
                    uint s = (j + 1) / 4;
                    x += sched[s % 3];
                    y += sched[(s + 1) % 3] + s;
                }
            }
            subs[2 * frame] = y.x;
            subs[2 * frame + 1] = y.y;
            a = x.x;
            b = x.y;
        }
        last[0] = a;
        last[1] = b;
      """,
    )


def frame_keys(key, count):
    return _split_kernel()(
        inputs=[key],
        template=[("Count", count)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(count, 2), (2,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )


@functools.lru_cache(maxsize=2)
def compatible_keys(count):
    # Check both actual packet sizes, without specializing a test-only kernel.
    key = mx.random.key(42)
    subs, last = frame_keys(key, count)
    expected = []
    for _ in range(count):
        key, sub = mx.random.split(key)
        expected.append(sub)
    return (
        mx.array_equal(last, key).item()
        and mx.array_equal(subs, mx.stack(expected)).item()
    )
