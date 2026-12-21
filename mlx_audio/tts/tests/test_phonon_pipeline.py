"""Small deterministic tests for the dense and quantized Phonon pipeline. No model download."""

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_audio.tts.models.pocket_tts.conditioners import (
    CategoricalConditioner,
    ContinuousConditioner,
)
from mlx_audio.tts.models.pocket_tts.phonon import Pipeline, kernels
from mlx_audio.tts.models.pocket_tts.phonon.quantized import Packed

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Phonon accelerators require Metal"
)


@pytest.mark.parametrize("count", [1, 28])
@pytest.mark.parametrize("seed", [0, 42, 0x1BBAC0123456, 0xFFFFFFFFFFFFFFFF])
def test_frame_keys_match_sequential_mlx(seed, count):
    key = mx.random.key(seed)
    actual, last = kernels.frame_keys(key, count)
    expected = []
    for _ in range(count):
        key, sub = mx.random.split(key)
        expected.append(sub)
    np.testing.assert_array_equal(actual, mx.stack(expected))
    np.testing.assert_array_equal(last, key)


@pytest.mark.parametrize("pos", [0, 15, 16, 105, 255])
@pytest.mark.parametrize("heads", [4, 6])
def test_step_matches_rotary_attention(pos, heads):
    width = heads * 64
    qkv = mx.random.normal((3, heads, 32, 2), key=mx.random.key(42))
    cache = mx.random.normal((256, 2 * width), key=mx.random.key(2))
    ctl = mx.array([0, pos, 256, 2, 4], mx.float32)
    y, updated = kernels.step(qkv.reshape(-1), cache, ctl)
    # Compute the reference angles in float64, independently of Metal math.
    theta = pos * np.exp(-np.arange(32) * (np.log(10000.0) / 32))

    def rotate(x):
        a, b = np.moveaxis(np.asarray(x), -1, 0)
        rotated = np.stack(
            [
                a * np.cos(theta) - b * np.sin(theta),
                a * np.sin(theta) + b * np.cos(theta),
            ],
            axis=-1,
        )
        return mx.array(rotated.reshape(heads, 64), dtype=mx.float32)

    q, k, v = rotate(qkv[0]), rotate(qkv[1]), qkv[2].reshape(heads, 64)
    prefix = mx.concatenate([cache[:pos], mx.stack([k, v]).reshape(1, -1)])
    keys, values = (a.reshape(-1, heads, 64) for a in mx.split(prefix, 2, axis=-1))
    scores = mx.sum(keys * q, axis=-1) / 8.0
    expected = mx.sum(mx.softmax(scores, axis=0)[..., None] * values, axis=0)
    np.testing.assert_array_equal(updated[:pos], cache[:pos])
    np.testing.assert_array_equal(updated[pos, width:], v.reshape(-1))
    # An FP32 frequency error grows with position. A rotation moves each
    # pair in proportion to its radius, even if one component is near zero.
    actual = np.asarray(updated[pos, :width]).reshape(-1, 2)
    reference = np.asarray(k).reshape(-1, 2)
    error = np.linalg.norm(actual - reference, axis=-1)
    radius = np.linalg.norm(reference, axis=-1)
    np.testing.assert_array_less(
        error, (2 * pos + 4) * np.finfo(np.float32).eps * radius
    )
    np.testing.assert_allclose(y.reshape(heads, 64), expected, atol=5e-5)


@pytest.mark.parametrize(
    "flow_type,width,ff_dim",
    [("lsd", 256, 480), ("drifting", 256, 1024), ("drifting", 384, 1536)],
)
def test_supported_layout_rejects_incompatible_flow_and_codec(flow_type, width, ff_dim):
    from mlx_audio.tts.models.pocket_tts.phonon.model import supported_layout

    flow = SimpleNamespace(
        flow_type=flow_type,
        ldim=32,
        flow=SimpleNamespace(dim=192, depth=4),
        transformer=SimpleNamespace(
            d_model=width,
            hidden_scale=ff_dim / width,
            gelu="erf",
            num_heads=width // 64,
            num_layers=6,
            max_period=10000,
        ),
    )
    codec = SimpleNamespace(
        transformer=SimpleNamespace(
            num_heads=2, num_layers=12, context=250, max_period=10000
        ),
        gelu="erf",
        sample_rate=24000,
        frame_rate=12.5,
        seanet=SimpleNamespace(
            ratios=[6, 5, 4], n_residual_layers=1, pad_mode="constant"
        ),
    )
    voice = SimpleNamespace(names=range(9)) if flow_type == "lsd" else None
    model = SimpleNamespace(
        config=SimpleNamespace(flow_lm=flow, mimi=codec),
        flow_lm=SimpleNamespace(voice_name=voice, _conditioning_embedding=object()),
    )
    assert supported_layout(model) == (width, ff_dim)
    for obj, attr, invalid in [
        (flow.transformer, "hidden_scale", 3.0),
        (flow.flow, "depth", 5),
        (codec.transformer, "context", 128),
        (codec.seanet, "ratios", [6, 4, 5]),
        (codec.seanet, "n_residual_layers", 2),
        (codec.seanet, "pad_mode", "edge"),
        (model.flow_lm, "voice_name", SimpleNamespace(names=range(8))),
    ]:
        original = getattr(obj, attr)
        setattr(obj, attr, invalid)
        assert supported_layout(model) is None
        setattr(obj, attr, original)


def synthetic_pipeline(stop, limit):
    """Use split keys as packets so an incorrect lookahead is observable."""
    pipeline = object.__new__(Pipeline)
    pipeline._local = threading.local()
    pipeline._speaker = None
    pipeline._prompt_layers = None
    pipeline.flow = SimpleNamespace(layers=range(6))
    pipeline.width = 256
    pipeline.count = 28
    pipeline.worker = ThreadPoolExecutor(max_workers=1)

    class Conditioner:
        def prepare(self, text):
            return mx.zeros((1, len(text.split())), mx.int32)

        def __call__(self, tokens):
            return mx.zeros((*tokens.shape, 256))

    pipeline.conditioner = Conditioner()
    pipeline.prefill = lambda x, capacity, prefix=(): x
    pipeline.silence = pipeline.bos = pipeline.empty = mx.zeros(32)

    def block(count):
        def run(cond, ctl, raw, prev, cache, state, key, std):
            packet_keys, last = kernels.frame_keys(key, count)
            ctl = mx.array([0, 1, min(limit, stop), 0, 4], mx.float32)
            return list(packet_keys), ctl, raw, prev, cache, state, last

        return run

    pipeline.first, pipeline.block = block(1), block(pipeline.count)
    mx.eval(pipeline.silence)
    return pipeline


def synthetic_stream(stop, limit, pipeline=None, *, local=False):
    if pipeline is None:
        pipeline = synthetic_pipeline(stop, limit)
    if local:
        pipeline._local.stream = mx.new_stream(mx.gpu)
    lm = SimpleNamespace(
        conditioner=lambda x: x.tokens, _conditioning_embedding=mx.zeros(256)
    )
    mx.eval(lm._conditioning_embedding)
    model = SimpleNamespace(flow_lm=lm)
    sampling = SimpleNamespace(temperature=0.8, eos_threshold=4.0)
    prepared = SimpleNamespace(tokens=mx.zeros((1, 1, 256)))
    return pipeline.generate(model, mx.zeros(256), prepared, limit, 0, sampling)


@pytest.mark.parametrize("stop", [0, 1, 2, 28, 29, 30, 57, 58, 70, 100])
@pytest.mark.parametrize("local", [False, True])
def test_packet_keys_and_rng_respect_stop_and_limit(stop, local):
    mx.random.seed(123)
    key, _ = mx.random.split(mx.random.key(123))  # prefill
    packets = list(synthetic_stream(stop, 70, local=local))
    assert len(packets) == min(stop, 70)
    for packet in packets:
        key, expected = mx.random.split(key)
        np.testing.assert_array_equal(packet, expected)
    if stop < 70:
        key, _ = mx.random.split(key)
    np.testing.assert_array_equal(mx.random.state[0], key)


@pytest.mark.parametrize("local", [False, True])
def test_close_consumes_only_delivered_packets(local):
    mx.random.seed(77)
    stream = synthetic_stream(83, 100, local=local)
    for _ in range(7):
        next(stream)
    stream.close()
    key = mx.random.key(77)
    for _ in range(8):
        key, _ = mx.random.split(key)
    np.testing.assert_array_equal(mx.random.state[0], key)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("consumed", [1, 7, 29])
def test_reseed_invalidates_lookahead_at_group_boundary(local, consumed):
    mx.random.seed(42)
    stream = synthetic_stream(60, 70, local=local)
    for _ in range(consumed):
        next(stream)
    mx.random.seed(11)
    key = mx.random.key(11)
    # The first packet has no lookahead. Later packets belong to a group
    # already sampled through frame 29 before the caller changed the key.
    if consumed > 1:
        for _ in range(consumed, 29):
            next(stream)
            key, _ = mx.random.split(key)
    _, expected = mx.random.split(key)
    np.testing.assert_array_equal(next(stream), expected)
    stream.close()


PACKINGS = [
    ("affine", bits, group) for group in (32, 64, 128) for bits in (1, 2, 3, 4, 5, 6, 8)
] + [("mxfp4", 4, 32), ("mxfp8", 8, 32), ("nvfp4", 4, 16)]


@pytest.mark.parametrize("mode,bits,group", PACKINGS)
def test_packed_projections_match_mlx(mode, bits, group):
    mx.random.seed(11)
    layer = nn.QuantizedLinear(256, 128, True, group, bits, mode)
    w = Packed.from_layer(layer)
    assert w.shape == (128, 256)
    x = mx.random.normal((16, 256))
    ctl = mx.array([0, 5, 26, 4, 4], mx.float32)
    op = kernels.Linear(w, layer.bias)
    assert op.packed.dtype == mx.uint32
    assert op.packed.nbytes == 128 * 256 * bits // 8
    # Compare the fused vector kernel to an independent MLX matmul.
    np.testing.assert_allclose(op(x[0], ctl), layer(x[0]), atol=3e-6, rtol=2e-5)
    scale = mx.random.normal((128,))
    skip = mx.random.normal((16, 128))
    expected = (layer(x) - layer.bias) * scale + skip
    actual = kernels.matrix(x, w, scale=scale, skip=skip)[0]
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=2e-5)


@pytest.mark.parametrize(
    "mode,bits,group",
    [("affine", 3, 32), ("mxfp4", 4, 32), ("mxfp8", 8, 32), ("nvfp4", 4, 16)],
)
def test_packed_norm_modulation_and_residual(mode, bits, group):
    mx.random.seed(100)
    layer = nn.QuantizedLinear(192, 192, True, group, bits, mode)
    w = Packed.from_layer(layer)
    norm = (mx.random.normal((192,)), mx.random.normal((192,)))
    ada = mx.random.normal((1152,))
    x, skip = mx.random.normal((2, 192))
    ctl = mx.array([3, 5, 26, 4, 4], mx.float32)
    dense = mx.dequantize(
        w.weight, w.scales, w.biases, group, bits, mode, dtype=mx.float32
    )

    def project(weight, modulation, offset):
        a = kernels.Linear(weight, layer.bias, norm=norm, activation=2)
        b = kernels.Linear(weight, layer.bias)
        h = a(x, ctl, mod=modulation, offset=offset)
        return b(h, ctl, skip=skip, mod=modulation, offset=offset + 384)

    np.testing.assert_allclose(
        project(w, ada, 576), project(dense, ada[576:], 0), atol=6e-6, rtol=2e-5
    )


@pytest.mark.parametrize("eos_bits", [None, 4, 8])
def test_mixed_condition_and_eos(eos_bits):
    mx.random.seed(101)
    linear = nn.QuantizedLinear(256, 192, True, 32, 4)
    eos = (
        nn.Linear(256, 1)
        if eos_bits is None
        else nn.QuantizedLinear(256, 1, True, 32, eos_bits)
    )
    proj = kernels.join_linear(
        [Packed.from_layer(linear), Packed.from_layer(eos) if eos_bits else eos.weight],
        [linear.bias, eos.bias],
        activation=2,
    )
    x = mx.random.normal((256,))
    y = proj(x, mx.array([0, 5, 26, 4, 4], mx.float32))
    np.testing.assert_allclose(
        y, mx.concatenate([nn.silu(linear(x)), eos(x)]), atol=3e-6, rtol=2e-5
    )


@pytest.mark.parametrize(
    "mode,bits,group",
    [("affine", 4, 32), ("mxfp4", 4, 32), ("mxfp8", 8, 32), ("nvfp4", 4, 16)],
)
def test_quantized_duration_keeps_floating_activations(mode, bits, group):
    c = ContinuousConditioner(128, 256, 1)
    c.output_proj = nn.QuantizedLinear.from_linear(c.output_proj, group, bits, mode)
    values = mx.array([0.0, -1.25])
    phase = values[:, None] * c._freqs
    expected = c.output_proj(mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=-1))
    np.testing.assert_array_equal(c(values), expected)


def test_packed_rejects_malformed_metadata():
    layer = nn.QuantizedLinear(256, 128, False, 32, 4)
    layer.scales = layer.scales[:, :-1]
    with pytest.raises(ValueError, match="shape"):
        Packed.from_layer(layer)


def test_compiled_wrappers_are_released_when_the_worker_exits(monkeypatch):
    from mlx_audio.tts.models.pocket_tts.phonon import _compile_for_weights

    wrappers = []

    def compile_fn(fn):
        wrappers.append(weakref.ref(fn))
        return fn

    monkeypatch.setattr(mx, "compile", compile_fn)
    project = _compile_for_weights(lambda x: x + 1)
    assert project(1) == 2
    with ThreadPoolExecutor(1) as worker:
        assert worker.submit(project, 2).result() == 3
        assert worker.submit(project, 3).result() == 4
        assert len(wrappers) == 2
    assert wrappers[0]() is not None
    assert wrappers[1]() is None


def test_packed_graphs_reused_on_workers_keep_their_own_weights():
    from concurrent.futures import ThreadPoolExecutor

    from mlx_audio.tts.models.pocket_tts.phonon import _compile_for_weights

    def build(layer):
        w = Packed.from_layer(layer)
        return _compile_for_weights(lambda x: w.matmul(x))

    x = mx.random.normal((16, 128), key=mx.random.key(42))
    mx.eval(x)
    for mode, bits, group in [
        ("affine", 8, 32),
        ("mxfp8", 8, 32),
        ("nvfp4", 4, 16),
    ] * 2:
        layer = nn.QuantizedLinear(128, 128, False, group, bits, mode)
        project = build(layer)
        expected = np.asarray(layer(x))
        np.testing.assert_array_equal(project(x), expected)
        with ThreadPoolExecutor(max_workers=1) as pool:
            actual = pool.submit(lambda: np.asarray(project(x))).result()
            np.testing.assert_array_equal(actual, expected)
        del project


@pytest.mark.parametrize("phases,left", [(1, 1), (6, 2)])
def test_convolution_prepends_history_without_changing_skip(phases, left):
    x = mx.random.normal((17, 32), key=mx.random.key(42))
    shape = (32, 64) if phases == 1 else (phases, 32, 64)
    w = mx.random.normal(shape, key=mx.random.key(43))
    history = mx.random.normal((left, 32), key=mx.random.key(44))
    expected, skip = kernels.matrix(x, w, act=2, keep=True)
    actual, residual = kernels.matrix(x, w, act=2, keep=True, history=history)
    np.testing.assert_array_equal(actual, mx.concatenate([history, expected]))
    np.testing.assert_array_equal(residual, skip)


@pytest.mark.parametrize("start, rows", [(0, 16), (1, 448), (29, 448)])
def test_codec_window_matches_causal_reference(start, rows):
    qkv = mx.random.normal((rows, 384), key=mx.random.key(42))
    cache = mx.random.normal((256, 256), key=mx.random.key(43))
    ctl = mx.array([start, 7, 100, 3, 4], mx.float32)
    actual, retained = kernels.window(qkv, cache, ctl)
    query, combined = kernels.rotate(qkv, cache, ctl)
    np.testing.assert_array_equal(retained, combined[-256:])

    # Use an independent FP64 reference. GPU matmul can round the inputs.
    def heads(x):
        return np.asarray(x).reshape(-1, 2, 64).swapaxes(0, 1).astype(np.float64)

    keys, values = (heads(x) for x in mx.split(combined, 2, axis=-1))
    scores = (heads(query) @ keys.swapaxes(1, 2)) / 8
    q = np.arange(rows)[:, None]
    k = np.arange(rows + 256) - 256
    valid = (q >= k) & (q - k < 250) & (k >= -16 * start)
    p = np.exp(np.where(valid, scores, -np.inf))
    ref = p / p.sum(axis=-1, keepdims=True) @ values
    np.testing.assert_allclose(
        actual, ref.swapaxes(0, 1).reshape(rows, 128), atol=3e-6, rtol=2e-5
    )


def _assert_first_packet(actual, kv, expected, history):
    # The two Metal programs can round differently on the live rows.
    # Require exact empty history and use the rolling attention error bound
    # for the 16 newly computed rows and their output.
    np.testing.assert_array_equal(kv[:-16], history[:-16])
    np.testing.assert_allclose(kv[-16:], history[-16:], atol=3e-6, rtol=2e-5)
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=2e-5)


def test_initial_attention_matches_empty_window_and_next_packet():
    x = mx.random.normal((16, 128), key=mx.random.key(42))
    w = mx.random.normal((384, 128), key=mx.random.key(43)) / 12
    norm = mx.random.normal((256,), key=mx.random.key(44))
    first = mx.array([0, 7, 42, 3, 4], mx.float32)
    qkv = kernels.matrix(kernels.normalize(x, norm), w)[0]
    expected, history = kernels.window(qkv, mx.zeros((256, 256)), first)
    actual, kv = kernels.initial_attention(x, w, norm)
    _assert_first_packet(actual, kv, expected, history)
    # A single packet can also follow nonempty history. Its size alone
    # must never cause the previous keys and values to be discarded.
    second = mx.array([1, 7, 42, 3, 4], mx.float32)
    following, updated = kernels.window(qkv, kv, second)
    np.testing.assert_array_equal(updated[-32:-16], kv[-16:])
    assert not mx.array_equal(actual, following).item()


@pytest.mark.parametrize("packets", [1, 28])
def test_codec_ffn_matches_separate_projections(packets):
    def random(seed, *shape):
        return mx.random.normal(shape, key=mx.random.key(seed)) / 10

    rows = 16 * packets
    x = random(0, rows, 128)
    att = random(1, rows, 128)
    proj = random(2, 128, 128)
    up = random(3, 384, 128)
    down = random(4, 128, 384)
    norm = random(5, 256)
    scales = [random(6, 128), random(7, 128)]
    residual = kernels.matrix(att, proj, skip=x, scale=scales[0])[0]
    h = kernels.matrix(kernels.normalize(residual, norm), up, act=1)[0]
    expected = kernels.matrix(h, down, skip=residual, scale=scales[1])[0]
    actual = kernels.codec_ffn(x, att, proj, up, down, norm, scales)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("packed_idx", [0, 1, 2, 3])
def test_initial_mixed_codec_preserves_packed_projection(packed_idx):
    from mlx_audio.tts.models.pocket_tts.phonon.model import Layer

    def weight(i, n, k):
        if i == packed_idx:
            return Packed.from_layer(nn.QuantizedLinear(k, n, False, 32, 4))
        return mx.random.normal((n, k), key=mx.random.key(i)) / 12

    dims = [(384, 128), (128, 128), (384, 128), (128, 384)]
    q, o, f, g = (weight(i, *shape) for i, shape in enumerate(dims))
    norm = mx.concatenate([mx.ones(128), mx.zeros(128)])
    scale = mx.full((128,), 0.1)
    layer = SimpleNamespace(
        weights=(q, o, f, g), norms=(norm, norm), scales=(scale, scale)
    )
    x = mx.random.normal((16, 128), key=mx.random.key(42))
    empty = mx.zeros((256, 256))
    ctl = mx.array([0, 7, 42, 3, 4], mx.float32)
    actual, kv = Layer.batch(layer, x, ctl, empty, initial=True)
    qkv = kernels.matrix(kernels.normalize(x, norm), q)[0]
    att, expected_kv = kernels.window(qkv, empty, ctl)
    residual = kernels.matrix(att, o, skip=x, scale=scale)[0]
    h = kernels.matrix(kernels.normalize(residual, norm), f, act=1)[0]
    expected = kernels.matrix(h, g, skip=residual, scale=scale)[0]
    if packed_idx == 0:
        # Packed QKV uses the same rolling attention on both sides.
        np.testing.assert_array_equal(kv, expected_kv)
        np.testing.assert_array_equal(actual, expected)
    else:
        _assert_first_packet(actual, kv, expected, expected_kv)


@pytest.mark.parametrize("mode,bits,group", PACKINGS)
def test_packed_mimi_tiles_match_quantized_gelu(mode, bits, group, monkeypatch):
    """Cover both tile axes, all group boundaries and a strided input."""
    mx.random.seed(19)
    layer = nn.QuantizedLinear(128, 48, False, group, bits, mode)
    w = Packed.from_layer(layer)
    x = mx.random.normal((128, 48)).T
    # MLX can use a lower-precision matmul on some devices and shapes.
    # Compare against an independent FP32 dot product at the same weights.
    dense = mx.dequantize(
        w.weight, w.scales, w.biases, group, bits, mode, dtype=mx.float32
    )
    expected = nn.gelu(mx.array(np.asarray(x) @ np.asarray(dense).T))

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("A full Mimi tile should execute the packed Metal kernel")

    monkeypatch.setattr(Packed, "matmul", unexpected_fallback)
    actual = kernels.matrix(x, w, act=1)[0]
    np.testing.assert_allclose(actual, expected, atol=6e-6, rtol=2e-5)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_packed_buffers_preserve_all_bits(dtype):
    # These words would be NaNs or subnormals if interpreted as float32.
    words = mx.array([0xFFFFFFFF, 0x7F800001, 0xFFC01234, 1], mx.uint32)
    weights = mx.tile(words, (16, 2))
    scales = mx.full((16, 1), 0.125, dtype=dtype)
    w = Packed(weights, scales, -scales, "affine", 8, 32)
    op = kernels.Linear(w, mx.ones((16,)))
    np.testing.assert_array_equal(op.packed, weights)
    np.testing.assert_array_equal(w.decoder_buffer[: weights.size], weights.flatten())
    x = mx.random.normal((16, 32), key=mx.random.key(42))
    codes = np.asarray(weights).view(np.uint8).astype(np.float32)
    expected = np.asarray(x) @ ((codes - 1) * 0.125).T
    ctl = mx.array([0, 5, 26, 4, 4], mx.float32)
    np.testing.assert_allclose(op(x[0], ctl), expected[0] + 1, atol=5e-5, rtol=2e-5)
    np.testing.assert_allclose(kernels.matrix(x, w)[0], expected, atol=5e-5, rtol=2e-5)


@pytest.mark.parametrize("rows,cols", [(15, 128), (16, 33)])
def test_packed_incomplete_tiles_use_mlx(rows, cols):
    layer = nn.QuantizedLinear(128, cols, False, 32, 4)
    w = Packed.from_layer(layer)
    x = mx.random.normal((rows, 128), key=mx.random.key(4))
    np.testing.assert_array_equal(kernels.matrix(x, w, act=1)[0], nn.gelu(layer(x)))


@pytest.mark.parametrize("failure", [None, "setup", "compilation", "keys", "prime"])
def test_warmup_preserves_rng_and_falls_back_on_failure(monkeypatch, failure):
    from mlx_audio.tts.models.pocket_tts import phonon

    calls = []

    def warmup():
        calls.append("compile")
        if failure == "compilation":
            raise RuntimeError("Metal compilation failed")
        # Run a real dispatch on the compiler thread, without public RNG draws.
        mx.eval(kernels.normalize(mx.ones((1, 128)), mx.ones(256)))

    def prime(*, local=False):
        if local:
            assert calls == ["compile", "prime"]
            return
        assert kernels._warmup.get() is None
        calls.append("prime")
        if failure == "prime":
            raise RuntimeError("Graph preparation failed")

    pipeline = SimpleNamespace(
        count=28, warmup=warmup, prime=prime, worker=ThreadPoolExecutor(max_workers=1)
    )

    def prepare(model, count):
        if failure == "setup":
            raise RuntimeError("Unsupported device")
        return pipeline

    if failure == "keys":
        monkeypatch.setattr(kernels, "compatible_keys", lambda count: count == 1)
    monkeypatch.setattr(phonon, "prepare", prepare)
    mx.random.seed(123)
    key = mx.random.state[0]
    worker = phonon.Warmup(None, 28)
    worker.wait(timeout=10)
    assert not worker.pending
    expected = [] if failure in ("setup", "keys") else ["compile"]
    if failure in (None, "prime"):
        expected.append("prime")
    assert calls == expected
    assert worker.pipeline is (pipeline if failure is None else None)
    assert mx.random.state[0] is key
    assert kernels._warmup.get() is None


@pytest.mark.parametrize("eager", [False, True])
def test_decode_primes_first_packet_and_defers_groups(monkeypatch, eager):
    from mlx_audio.tts.models.pocket_tts import phonon

    pipeline = synthetic_pipeline(30, 70)
    compilers = []
    pipeline.warmup = lambda: compilers.append(threading.get_ident())
    monkeypatch.setattr(phonon, "prepare", lambda model, count: pipeline)
    calls = []

    def observe(fn, count):
        def run(*args):
            calls.append((count, threading.get_ident()))
            return fn(*args)

        return run

    pipeline.first = observe(pipeline.first, 1)
    pipeline.block = observe(pipeline.block, 28)
    with pipeline.worker, ThreadPoolExecutor(1) as audio:
        monkeypatch.setattr(phonon, "_WARMUP_BUDGET", 10)
        before = mx.random.state[0]
        job = phonon.Warmup(None, 28, eager=eager)
        assert job.wait(timeout=10) is pipeline
        assert mx.random.state[0] is before
        worker = calls[0][1]
        loader = threading.get_ident()
        # The decoder must never be blocked on speculative compilation at exit.
        assert len(compilers) == 1 and compilers[0] not in (loader, worker)
        assert worker not in (loader, audio.submit(threading.get_ident).result())
        assert calls == ([(1, worker), (1, loader)] if eager else [(1, worker)])
        calls.clear()
        assert len(list(synthetic_stream(30, 70, pipeline))) == 30
        result = audio.submit(lambda: list(synthetic_stream(30, 70, pipeline)))
        assert len(result.result(timeout=10)) == 30
        assert [n for n, _ in calls] == [1, 28, 28] * 2
        assert [tid for _, tid in calls] == [loader if eager else worker] * 3 + [
            worker
        ] * 3


def test_local_prime_failure_keeps_worker_available(monkeypatch):
    from mlx_audio.tts.models.pocket_tts import phonon

    pipeline = synthetic_pipeline(30, 70)
    pipeline.warmup = lambda: None
    monkeypatch.setattr(phonon, "prepare", lambda model, count: pipeline)
    monkeypatch.setattr(phonon, "_WARMUP_BUDGET", 10)
    prime = pipeline.prime

    def fail_local(*, local=False):
        if local:
            raise RuntimeError("Unavailable local stream")
        prime()

    pipeline.prime = fail_local
    with pipeline.worker:
        job = phonon.Warmup(None, 28)
        assert job.pipeline is pipeline
        assert not hasattr(pipeline._local, "stream")
        assert len(list(synthetic_stream(30, 70, pipeline))) == 30


@pytest.mark.parametrize("offset", [0, 125])
def test_compiled_prompt_only_reads_live_tokens_and_current_speaker(offset):
    from mlx_audio.tts.models.pocket_tts.phonon import _compile_prompt, _prefill
    from mlx_audio.tts.models.pocket_tts.transformer import StreamingTransformer

    transformer = StreamingTransformer(256, 4, 6, 480)
    layers = transformer.layers
    flow = [
        SimpleNamespace(
            norms=[
                mx.concatenate([ln.weight, ln.bias])
                for ln in (layer.norm1, layer.norm2)
            ]
        )
        for layer in layers
    ]
    angles = kernels.prompt_angles(512)
    mx.eval(transformer.parameters(), angles)
    run = _compile_prompt(layers, angles, flow)
    for n in (9, 31, 32, 33, 34, 64, 34):
        x = mx.random.normal((1, n, 256))
        prefix = (
            tuple(
                tuple(mx.random.normal((1, 4, offset, 64)) for _ in range(2))
                for _ in layers
            )
            if offset
            else ()
        )
        expected = _prefill(
            SimpleNamespace(transformer=transformer), x, 512, prefix, angles=angles
        )
        actual = run(x, prefix)
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a[:, : offset + n], b[:, : offset + n])


@pytest.mark.parametrize("length", [1, 7, 34, 65, 256])
def test_prompt_cache_matches_growing_cache(length):
    from mlx_audio.tts.models.pocket_tts.phonon import _prefill
    from mlx_audio.tts.models.pocket_tts.transformer import StreamingTransformer

    transformer = StreamingTransformer(256, 4, 2, 480)
    x = mx.random.normal((1, length, 256), key=mx.random.key(42))
    caches = transformer.make_cache()
    transformer(x, caches)
    packed = _prefill(SimpleNamespace(transformer=transformer), x, 512)
    for layer, cache in zip(packed, caches):
        assert layer.shape == (1, 512, 512)
        for actual, expected in zip(
            mx.split(layer[0, :length], 2, axis=-1), cache.state
        ):
            np.testing.assert_array_equal(
                actual.reshape(length, 4, 64), expected[0].transpose(1, 0, 2)
            )
        np.testing.assert_array_equal(layer[0, length:], 0)


@pytest.mark.parametrize("width", [256, 384])
def test_prompt_packs_strided_speaker_and_last_position(width):
    from mlx_audio.tts.models.pocket_tts.phonon import _prefill
    from mlx_audio.tts.models.pocket_tts.transformer import StreamingTransformer

    transformer = StreamingTransformer(width, width // 64, 2, 4 * width)
    lm = SimpleNamespace(transformer=transformer)
    prompt = mx.random.normal((1, 256, width), key=mx.random.key(42))
    caches = transformer.make_cache()
    prefix = []
    for i, cache in enumerate(caches):
        kv = mx.random.normal((2, 1, width // 64, 1031, 64), key=mx.random.key(i))
        cache.state = kv[0, :, :, :1024], kv[1, :, :, :1024]
        prefix.append(cache.state)
    packed = _prefill(lm, prompt, 1280, prefix, angles=kernels.prompt_angles(1280))
    transformer(prompt, caches)
    for result, cache in zip(packed, caches):
        for x, y in zip(mx.split(result[0], 2, axis=-1), cache.state):
            np.testing.assert_array_equal(
                x, y[0].transpose(1, 0, 2).reshape(1280, width)
            )
    with pytest.raises(ValueError, match="capacity"):
        _prefill(lm, prompt, 1279, prefix)


@pytest.mark.parametrize("width", [256, 384])
def test_drifting_step_matches_speaker_conditioned_flow(width):
    from mlx.utils import tree_flatten

    from mlx_audio.tts.models.pocket_tts.flow_lm import FlowLMModel
    from mlx_audio.tts.models.pocket_tts.mlp import SimpleMLPAdaLN
    from mlx_audio.tts.models.pocket_tts.phonon import _prefill
    from mlx_audio.tts.models.pocket_tts.phonon.model import Flow
    from mlx_audio.tts.models.pocket_tts.transformer import StreamingTransformer

    mx.random.seed(42)
    lm = FlowLMModel(
        None,
        SimpleMLPAdaLN(32, 192, 32, width, 4, num_time_conds=0),
        StreamingTransformer(width, width // 64, 6, 4 * width),
        dim=width,
        ldim=32,
        flow_type="drifting",
    )
    lm.num_speakers = CategoricalConditioner(31, 4, width)
    lm.cache_conditioning()
    weights = {"flow_lm." + k: v for k, v in tree_flatten(lm.parameters())}
    flow = Flow(SimpleNamespace(flow_lm=lm), weights)
    reference = lm.make_cache()
    speaker = mx.random.normal((1, 9, width), key=mx.random.key(43))
    lm.transformer(speaker, reference)
    prefix = tuple(c.state for c in reference)
    prompt = mx.random.normal((1, 5, width), key=mx.random.key(44))
    packed = [layer[0] for layer in _prefill(lm, prompt, 64, prefix)]
    lm.transformer(prompt, reference)
    for cache, kv in zip(reference, packed):
        for x, y in zip(cache.state, mx.split(kv[:14], 2, axis=-1)):
            np.testing.assert_array_equal(x[0].transpose(1, 0, 2).reshape(14, width), y)
    assert all(k.shape[2] == v.shape[2] == 9 for k, v in prefix)
    key = mx.random.key(45)
    expected, _ = lm(
        lm.bos_emb.reshape(1, 1, 32),
        mx.zeros((1, 0, width)),
        reference,
        1,
        1.0,
        None,
        4.0,
        noise_key=key,
    )
    _, raw, latent, _ = flow.step(
        lm._conditioning_embedding.reshape(-1),
        mx.random.normal((1, 32), key=key),
        mx.array([0, 14, 8, 2, 4], mx.float32),
        flow.bos,
        packed,
    )
    np.testing.assert_allclose(raw, expected[0], atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(raw, latent)


@pytest.mark.parametrize("width", [256, 384, 1024, 1536])
def test_bf16_projection_preserves_weights_and_fp32_norm(width):
    weight = mx.random.normal((64, width), key=mx.random.key(42)).astype(mx.bfloat16)
    norm = (mx.ones(width), mx.full((width,), 0.125))
    x = mx.random.normal((width,), key=mx.random.key(1))
    ctl = mx.array([0, 10, 20, 2, 4], mx.float32)
    compact = kernels.Linear(weight, norm=norm)
    dense = kernels.Linear(weight.astype(mx.float32), norm=norm)
    assert compact.params.nbytes == weight.nbytes + 2 * width * 4
    np.testing.assert_array_equal(compact(x, ctl), dense(x, ctl))


def test_reload_abandons_warmup_before_priming(monkeypatch):
    from mlx_audio.tts.models.pocket_tts import phonon

    entered, release = threading.Event(), threading.Event()

    def hold():
        entered.set()
        assert release.wait(timeout=10)

    pipeline = synthetic_pipeline(30, 70)
    pipeline.warmup = hold
    pipeline.prime = lambda: pytest.fail("A discarded checkpoint should not be primed")
    monkeypatch.setattr(phonon, "prepare", lambda model, count: pipeline)
    with pipeline.worker:
        job = phonon.Warmup(None, 28)
        try:
            assert entered.wait(timeout=10)
            job.cancel()
        finally:
            release.set()
        assert job.wait(timeout=10) is None
        assert not job.pending
        assert job.pipeline is None


def test_shutdown_stops_warmup_between_shaders(monkeypatch):
    from mlx_audio.tts.models.pocket_tts import phonon

    stopping = threading.Event()
    monkeypatch.setattr(
        threading.main_thread(), "is_alive", lambda: not stopping.is_set()
    )
    monkeypatch.setattr(kernels, "compatible_keys", lambda count: True)
    pipeline = synthetic_pipeline(30, 70)
    monkeypatch.setattr(phonon, "prepare", lambda model, count: pipeline)
    submitted = []

    def warmup():
        dispatch = kernels._warmup.get()
        assert not threading.current_thread().daemon
        dispatch("first", mx.zeros(1))
        stopping.set()
        dispatch("second", mx.zeros(1))

    monkeypatch.setattr(mx, "async_eval", lambda outputs: submitted.append(outputs))
    pipeline.warmup = warmup
    pipeline.prime = lambda: pytest.fail("No priming during shutdown")
    with pipeline.worker:
        job = phonon.Warmup(None, 28)
        assert job.wait(timeout=10) is None
        assert not job.pending
        assert len(submitted) == 1
        assert job.pipeline is None


def test_decode_worker_errors_reach_caller():
    pipeline = synthetic_pipeline(70, 70)
    block = pipeline.block
    calls = 0

    def fail_lookahead(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("lookahead failed")
        return block(*args)

    pipeline.block = fail_lookahead
    with pipeline.worker:
        stream = synthetic_stream(70, 70, pipeline)
        for _ in range(29):
            next(stream)
        with pytest.raises(RuntimeError, match="lookahead failed"):
            next(stream)


@pytest.mark.parametrize("count,initial", [(1, True), (1, False), (28, False)])
def test_decode_group_keeps_frame_order_and_state_across_tiles(count, initial):
    from mlx_audio.tts.models.pocket_tts.phonon import _compile_block

    # Encode the current frame in the latent. Carry a separate recurrent
    # cache and stop counter across the boundaries of each compiled trace.
    def step(cond, noise, ctl, raw, cache):
        value = raw + cond
        return ctl + 1, value, value + cache[0][0], [cache[0] + 1]

    def decode(latents, start, state, **kwargs):
        assert kwargs.get("initial", False) == initial
        return mx.stack(latents[1:]), [state[0] + len(latents) - 1]

    block = _compile_block(
        SimpleNamespace(step=step),
        SimpleNamespace(decode=decode),
        count,
        initial=initial,
    )
    key = mx.random.key(42)
    frames, ctl, raw, prev, cache, state, last = block(
        mx.ones((1,)),
        mx.zeros((1,)),
        mx.zeros((1,)),
        mx.zeros((1,)),
        [mx.zeros((32, 1))],
        [mx.zeros((1,))],
        key,
        mx.array(0.5),
    )
    np.testing.assert_array_equal(mx.concatenate(frames), np.arange(count) * 2 + 1)
    for x in (ctl, raw, cache[0][0], state[0]):
        np.testing.assert_array_equal(x, np.array([count]))
    np.testing.assert_array_equal(prev, frames[-1])
    for _ in range(count):
        key, _ = mx.random.split(key)
    np.testing.assert_array_equal(last, key)


def test_batched_decode_keeps_rows_and_state_across_groups():
    from mlx_audio.tts.models.pocket_tts.phonon import _compile_group

    def step(cond, noise, ctl, raw, cache):
        value = raw + cond
        return ctl + 1, value, value + cache[0], [cache[0] + 1]

    def decode(latents, start, state, *, initial):
        assert initial == (len(latents) == 2)
        return mx.stack(latents[1:], axis=1), [state[0] + len(latents) - 1]

    group = _compile_group(
        SimpleNamespace(step=step), SimpleNamespace(decode=decode), batched=True
    )
    cond = mx.array([[1.0], [2.0]])
    zero = mx.zeros_like(cond)
    ctl = raw = prev = zero
    cache = state = [zero]
    for offset, count in [(0, 1), (1, 8)]:
        pcm, ctl, raw, prev, cache, state = group(
            cond, zero, ctl, raw, prev, cache, state, count
        )
        n = np.arange(offset, offset + count)
        np.testing.assert_array_equal(pcm[:, :, 0], [2 * n + 1, 3 * n + 2])
        np.testing.assert_array_equal(prev, pcm[:, -1])
        for x in (ctl, cache[0], state[0]):
            np.testing.assert_array_equal(x, np.full((2, 1), offset + count))


def test_one_kernel_signature_across_batch_and_packet_sizes():
    x = mx.random.normal((4, 17, 128), key=mx.random.key(42))
    params = mx.ones((256,))
    expected = mx.stack([kernels.normalize(row, params) for row in x])
    signatures = []
    token = kernels._warmup.set(lambda signature, _: signatures.append(signature))
    try:
        single = kernels.normalize(x[0], params)
        last = kernels.normalize(x[:1], params)
        pair = kernels.normalize(x[:2, :8], params)
        full = kernels.normalize(x, params)
    finally:
        kernels._warmup.reset(token)

    # The packet length and number of requests only change the grid.
    assert len(signatures) == 4
    assert len(set(signatures)) == 1
    np.testing.assert_array_equal(single, expected[0])
    np.testing.assert_array_equal(last, expected[:1])
    np.testing.assert_array_equal(pair, expected[:2, :8])
    np.testing.assert_array_equal(full, expected)


def test_batched_flow_uses_per_request_positions_noise_and_stops():
    key = mx.random.key(42)
    ctl = mx.array([[0, 7, 9, 1, 0], [1, 21, 5, 0, 1], [2, 14, 7, 2, 0]], mx.float32)
    qkv = mx.random.normal((3, 768), key=key)
    # The kernel accepts a strided batch but each row must be contiguous.
    cache = mx.random.normal((3, 48, 512), key=key)[:, :24]
    att, updated = kernels.step(qkv, cache, ctl)
    noise = mx.random.normal((3, 10, 32), key=key)
    delta = mx.random.normal((3, 32), key=key)
    y = mx.ones((3, 193))
    stats = mx.arange(64, dtype=mx.float32)
    raw, latents, next_ctl = kernels.emit(delta, noise, y, stats, ctl)
    np.testing.assert_array_equal(next_ctl[:, 2], [1, 5, 4])
    for i, pos in enumerate((7, 22, 16)):
        a, kv = kernels.step(qkv[i], cache[i], ctl[i])
        np.testing.assert_allclose(att[i], a, atol=3e-6, rtol=2e-5)
        np.testing.assert_array_equal(updated[i, :pos], kv[:pos])
        expected = kernels.emit(delta[i], noise[i], y[i], stats, ctl[i])
        for batch, one in zip((raw, latents, next_ctl), expected):
            np.testing.assert_array_equal(batch[i], one)


@pytest.mark.parametrize("packed", [False, True])
def test_batched_codec_keeps_attention_and_convolution_history_separate(packed):
    def rand(*shape):
        return mx.random.normal(shape, key=mx.random.key(24)) / 10

    x = rand(3, 16, 128)
    norm = rand(256)
    q = rand(384, 128)
    ctl = mx.array([[0, 7, 42, 3, 4]] * 3, mx.float32)
    up = rand(6, 64, 256)
    history = rand(3, 18, 64)[:, -2:]
    if packed:
        q = Packed.from_layer(nn.QuantizedLinear(128, 384, False, 32, 4))

    def run(x, ctl, history):
        if packed:
            qkv = kernels.matrix(kernels.normalize(x, norm), q)[0]
            empty = mx.zeros(x.shape[:-2] + (256, 256))
            att, kv = kernels.window(qkv, empty, ctl)
        else:
            att, kv = kernels.initial_attention(x, q, norm)
        conv, skip = kernels.matrix(
            mx.concatenate([x[..., -1:, :], att], axis=-2),
            up,
            history=history,
            keep=True,
        )
        return kv, conv, skip

    batch = run(x, ctl, history)
    np.testing.assert_array_equal(batch[1][:, :2], history)
    for i in range(3):
        for ys, y in zip(batch, run(x[i], ctl[i], history[i])):
            np.testing.assert_allclose(ys[i], y, atol=3e-6, rtol=2e-5)


def test_batched_prompt_packs_broadcast_speaker_with_distinct_text():
    qkv = mx.random.normal((3, 12, 768), key=mx.random.key(32))
    angles = kernels.prompt_angles(64)
    prefix = tuple(
        mx.broadcast_to(
            mx.random.normal((1, 4, 7, 64), key=mx.random.key(i)), (3, 4, 7, 64)
        )
        for i in range(2)
    )
    q, cache = kernels.pack_prompt(qkv, angles, prefix, 64)
    for i in range(3):
        query, kv = kernels.pack_prompt(
            qkv[i : i + 1], angles, tuple(x[i : i + 1] for x in prefix), 64
        )
        np.testing.assert_array_equal(q[i], query[0])
        np.testing.assert_array_equal(cache[i : i + 1], kv)
