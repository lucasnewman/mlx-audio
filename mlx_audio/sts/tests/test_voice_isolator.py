"""Voice Isolator recurrence, checkpoint layout, streaming, and STS integration."""

import json
from dataclasses import asdict
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_map

from mlx_audio import audio_io
from mlx_audio.registry import classify_model
from mlx_audio.sts import load
from mlx_audio.sts.models.voice_isolator import (
    MODE_FILES,
    REPO_ID,
    Model,
    ModelConfig,
    Stream,
)
from mlx_audio.sts.models.voice_isolator.mamba import selective_scan
from mlx_audio.sts.models.voice_isolator.model import overlap_add
from mlx_audio.sts.utils import _is_voice_isolator

SR = 48000
TINY = dict(
    width=16,
    block_types=("transformer", "mamba"),
    num_heads=2,
    n_fft=64,
    hop_length=16,
    band_plan=((6000, 24000),),
    chunk_seconds=1.0,
    overlap_seconds=0.25,
)
CAUSAL = dict(causal=True, lookahead_frames_choices=(0, 2), mode_film=True)
DUAL = dict(dual_mode=True, lookahead_frames_choices=(0, 2), mode_film=True)


@pytest.fixture
def cpu():
    """Exact float32 products: GPU matmuls may use TF32."""
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def tiny(seed=0, **overrides):
    """A model whose every weight is random, so it changes its input."""
    model = Model(ModelConfig(**{**TINY, **overrides}))
    mx.random.seed(seed)
    model.update(
        tree_map(lambda p: 0.2 * mx.random.normal(p.shape), model.parameters())
    )
    mx.eval(model.parameters())
    return model


def clip(samples=2400, seed=0, batch=None):
    rng = np.random.default_rng(seed)
    shape = (samples,) if batch is None else (batch, samples)
    audio = rng.normal(0, 0.3, size=shape).astype(np.float32)
    # One window of silence: zero and reflect padding then agree at the start.
    audio[..., :64] = 0
    return audio


def run(stream, audio, sizes=(37, 101, 5)):
    pieces, position, index = [], 0, 0
    while position < audio.shape[-1]:
        step = sizes[index % len(sizes)]
        pieces.append(stream.push(audio[..., position : position + step]))
        position += step
        index += 1
    return np.concatenate(pieces + [stream.flush()], axis=-1)


@pytest.mark.parametrize("device", [mx.cpu, mx.gpu])
@pytest.mark.parametrize("carried", [False, True])
def test_selective_scan_matches_independent_numpy_recurrence(device, carried):
    rng = np.random.default_rng(13)
    batch, length, channels, states = 2, 19, 7, 3
    x = rng.normal(size=(batch, length, channels)).astype(np.float32)
    dt = rng.uniform(0, 0.3, size=x.shape).astype(np.float32)
    a = -rng.uniform(0.1, 2, size=(channels, states)).astype(np.float32)
    b, c = rng.normal(size=(2, batch, length, states)).astype(np.float32)
    d = rng.normal(size=channels).astype(np.float32)
    initial = rng.normal(size=(batch, channels, states)).astype(np.float32)
    state = initial.astype(np.float64) if carried else np.zeros(initial.shape)
    expected = []
    for i in range(length):
        delta = dt[:, i, :, None]
        state = np.exp(delta * a) * state + delta * b[:, i, None] * x[:, i, :, None]
        expected.append((state * c[:, i, None]).sum(-1) + d * x[:, i])
    previous = mx.default_device()
    mx.set_default_device(device)
    try:
        actual, last = selective_scan(
            *map(mx.array, (x, dt, a, b, c, d)),
            state=mx.array(initial) if carried else None,
        )
        mx.eval(actual, last)
    finally:
        mx.set_default_device(previous)
    np.testing.assert_allclose(
        np.array(actual), np.stack(expected, 1), atol=2e-6, rtol=2e-5
    )
    np.testing.assert_allclose(np.array(last), state, atol=2e-6, rtol=2e-5)


def test_overlap_add_sums_frames_a_hop_apart():
    frames = np.arange(2 * 7 * 10, dtype=np.float32).reshape(2, 7, 10)
    expected = np.zeros((2, 6 * 3 + 10), dtype=np.float32)
    for index in range(7):
        expected[:, index * 3 : index * 3 + 10] += frames[:, index]
    np.testing.assert_array_equal(np.array(overlap_add(mx.array(frames), 3)), expected)


def test_config_covers_every_bin_and_refuses_unknown_architectures():
    edges = ModelConfig().band_edges
    assert edges[0][0] == 0 and edges[-1][1] == 1025
    assert all(a[1] == b[0] for a, b in zip(edges, edges[1:]))
    config = ModelConfig.from_dict({**TINY, "grid_width": 8, "model_path": "x"})
    assert config.width == 16
    with pytest.raises(ValueError, match="Unsupported"):
        ModelConfig.from_dict({**TINY, "new_block": 3})
    with pytest.raises(ValueError, match="decoder_type"):
        ModelConfig.from_dict({**TINY, "decoder_type": "mask"})
    with pytest.raises(ValueError, match="look-ahead"):
        ModelConfig(**TINY, lookahead_frames_choices=(0, 2))


def save_release(path, model, prefix=""):
    weights = {prefix + k: v for k, v in tree_flatten(model.parameters())}
    weights["discriminator.weight"] = mx.zeros((1,))
    config = {k: v for k, v in asdict(model.config).items() if k != "model_type"}
    mx.save_safetensors(str(path), weights, metadata={"config": json.dumps(config)})


def test_released_layout_loads_strictly_by_mode(tmp_path):
    folder = tmp_path / "release"
    folder.mkdir()
    offline, streaming = tiny(1), tiny(2, **CAUSAL)
    save_release(folder / "denoiser.safetensors", offline, prefix="module.")
    save_release(folder / "denoiser_realtime.safetensors", streaming)
    for mode, source in (("offline", offline), ("streaming", streaming)):
        loaded = load(str(folder), mode=mode)
        assert loaded.config == source.config
        expected = dict(tree_flatten(source.parameters()))
        for key, value in tree_flatten(loaded.parameters()):
            np.testing.assert_array_equal(np.array(value), np.array(expected[key]))
    by_file = load(folder / "denoiser_realtime.safetensors")
    assert by_file.config.causal
    with pytest.raises(ValueError, match="mode must be"):
        load(str(folder), mode="live")
    weights = dict(tree_flatten(offline.parameters()))
    del weights["band_embedding"]
    mx.save_safetensors(
        str(folder / "denoiser.safetensors"),
        weights,
        metadata={"config": json.dumps(TINY)},
    )
    with pytest.raises(ValueError):
        load(str(folder))


@pytest.mark.parametrize(
    "available,requested", [("offline", "streaming"), ("streaming", "offline")]
)
@pytest.mark.parametrize("hub", [False, True])
def test_missing_mode_never_loads_the_other_checkpoint(
    tmp_path, available, requested, hub
):
    model = tiny(**CAUSAL) if available == "streaming" else tiny()
    save_release(tmp_path / MODE_FILES[available], model)
    with patch(
        "mlx_audio.sts.models.voice_isolator.model.get_model_path",
        return_value=tmp_path,
    ) as download:
        with pytest.raises(FileNotFoundError, match=MODE_FILES[requested]):
            load(REPO_ID if hub else tmp_path, mode=requested)
    if hub:
        assert download.call_args.kwargs["allow_patterns"] == [MODE_FILES[requested]]


def test_detection_by_repository_and_file_name(tmp_path):
    assert _is_voice_isolator("inworld/voice-isolator")
    assert not _is_voice_isolator("nvidia/NVIDIA-NemotronLabs-RE-USE")
    assert classify_model("voice_isolator") == "sts"
    (tmp_path / "denoiser.safetensors").touch()
    assert _is_voice_isolator(tmp_path)
    assert _is_voice_isolator(tmp_path / "denoiser.safetensors")
    (tmp_path / "config.json").write_text("{}")
    assert not _is_voice_isolator(tmp_path)


def test_zero_initialised_heads_leave_the_audio_unchanged(tmp_path):
    model = tiny()
    for head in model.denoise_decoder.heads:
        head[-1].weight = mx.zeros_like(head[-1].weight)
        head[-1].bias = mx.zeros_like(head[-1].bias)
    audio = clip(3501 * 2).reshape(3501, 2)
    result = model.generate(audio, sample_rate=SR, background=True)
    np.testing.assert_allclose(np.array(result.audio), audio, atol=1e-6)
    np.testing.assert_allclose(np.array(result.audios["background"]), 0, atol=1e-6)
    path = tmp_path / "input.wav"
    audio_io.write(str(path), audio, 16000)
    result = model.generate(path)
    assert result.audio.shape == (3501, 2) and result.sample_rate == 16000
    result = model.generate(path, output_sample_rate=SR)
    assert result.audio.shape == (10503, 2) and result.sample_rate == SR
    assert model.generate(audio[:, 0], sample_rate=SR).audio.shape == (3501,)


def test_chunks_crossfade_to_the_whole_clip():
    class Identity(Model):
        def __call__(self, audio):
            return audio

    model = Identity(ModelConfig(**TINY))
    audio = mx.array(clip(12345, batch=2))
    output = model.enhance(audio, chunk_seconds=0.1, overlap_seconds=0.02)
    np.testing.assert_allclose(np.array(output), np.array(audio), atol=3e-7)


@pytest.mark.parametrize("overrides", [CAUSAL, DUAL])
@pytest.mark.parametrize("lookahead,block", [(0, 1), (0, 3), (2, 4), (2, 7)])
def test_stream_equals_the_whole_clip_at_its_position(cpu, overrides, lookahead, block):
    model = tiny(4, **overrides)
    audio = clip()
    stream = model.stream(
        lookahead_frames=lookahead, block_frames=block, window_frames=0
    )
    assert stream.latency_samples == 64 + 16 * lookahead
    streamed = run(stream, audio)
    model.set_lookahead(lookahead)
    whole = np.array(model(mx.array(audio[None])))[0]
    assert streamed.shape == audio.shape and streamed.dtype == np.float32
    assert np.abs(whole - audio).max() > 0.05
    # The clip's end is reflect-padded in one pass and zero-padded in a stream.
    np.testing.assert_allclose(streamed[:-128], whole[:-128], atol=2e-5)


@pytest.mark.parametrize("overrides", [{**CAUSAL, "mode_film": False}, DUAL])
def test_interleaved_streams_keep_their_own_lookahead(cpu, overrides):
    model = tiny(10, **overrides)
    audio = clip(1200)
    expected = [run(model.stream(lookahead_frames=n), audio, (600,)) for n in (0, 2)]
    assert np.max(np.abs(expected[0] - expected[1])) > 1e-3

    first = model.stream(lookahead_frames=0)
    prefix = first.push(audio[:600])
    second = model.stream(lookahead_frames=2)
    other = second.push(audio[:600])
    out = np.concatenate([prefix, first.push(audio[600:]), first.flush()])
    np.testing.assert_allclose(out, expected[0], atol=2e-5)
    assert model.offline == model.config.dual_mode

    model.generate(audio, sample_rate=SR, lookahead_frames=0)
    out = np.concatenate([other, second.push(audio[600:]), second.flush()])
    np.testing.assert_allclose(out, expected[1], atol=2e-5)


def test_realtime_defaults_to_zero_lookahead_after_explicit_requests(cpu):
    # The release metadata says 2, but the realtime API defaults to 0.
    model = tiny(
        11, causal=True, lookahead_frames=2, lookahead_frames_choices=(0, 2, 4)
    )
    audio = clip(800)
    assert model.stream().latency_samples == model.config.n_fft
    expected = run(model.stream(lookahead_frames=0), audio, (800,))
    model.generate(audio, sample_rate=SR, lookahead_frames=4)
    assert model.stream().lookahead == 0
    result = model.generate(audio, sample_rate=SR)
    np.testing.assert_allclose(np.array(result.audio), expected, atol=2e-5)


@pytest.mark.parametrize("window,cache", [(0, None), (40, None), (40, 8)])
def test_stream_output_does_not_depend_on_the_pushes(cpu, window, cache):
    model = tiny(5, **CAUSAL)
    audio = clip(4800)
    outputs = [
        run(
            model.stream(
                lookahead_frames=2,
                window_frames=window,
                crossfade_frames=10,
                cache_frames=cache,
            ),
            audio,
            sizes,
        )
        for sizes in ((37, 101, 5), (16,), (4800,))
    ]
    np.testing.assert_allclose(outputs[1], outputs[0], atol=2e-5)
    np.testing.assert_allclose(outputs[2], outputs[0], atol=2e-5)


def test_windowed_stream_swaps_lanes_at_every_boundary(cpu):
    model = tiny(6, **CAUSAL)
    audio = clip(4800)
    windowed = model.stream(lookahead_frames=2, window_frames=40, crossfade_frames=10)
    plain = model.stream(lookahead_frames=2, window_frames=0)
    out, reference = run(windowed, audio), run(plain, audio)
    assert windowed.boundaries == list(range(40, 301, 40))
    # Identical until the first crossfade starts at frame 30.
    np.testing.assert_allclose(out[:400], reference[:400], atol=2e-5)
    assert np.abs(out - reference).max() > 1e-4


def test_padded_clips_stream_as_they_would_alone(cpu):
    model = tiny(7, **CAUSAL)
    clips = clip(4800, batch=2)
    clips[1, 3000:] = 0
    kwargs = dict(lookahead_frames=2, window_frames=40, crossfade_frames=10)
    together = run(model.stream(lengths=[4800, 3000], **kwargs), clips)
    assert together.shape == clips.shape
    for row, length in enumerate((4800, 3000)):
        alone = run(model.stream(**kwargs), clips[row, :length])
        np.testing.assert_allclose(together[row, :length], alone, atol=2e-5)


def test_attention_buffers_take_few_sizes_however_long_the_stream():
    # MLX keeps freed arrays for reuse by size: a past that grows by a block
    # at a time would hold gigabytes of them on the released model.
    model = tiny(8, **CAUSAL)
    stream = model.stream(block_frames=1, cache_frames=100, window_frames=0)
    audio = clip(9600)
    sizes = set()
    for start in range(0, len(audio), 16):
        stream.push(audio[start : start + 16])
        if stream.states[0].keys is not None:
            sizes.add(stream.states[0].keys.shape[2])
    assert sizes == {64, 128, 150}


def test_generate_streams_a_causal_checkpoint(cpu):
    model = tiny(9, **CAUSAL)
    audio = clip(30000)
    result = model.generate(audio, sample_rate=SR, lookahead_frames=2)
    expected = run(model.stream(lookahead_frames=2), audio, (24000,))
    np.testing.assert_allclose(np.array(result.audio), expected, atol=2e-5)


def test_stream_arguments_are_checked():
    with pytest.raises(ValueError, match="no streaming mode"):
        tiny().stream()
    model = tiny(**CAUSAL)
    with pytest.raises(ValueError, match="lookahead_frames must be one of"):
        model.stream(lookahead_frames=1)
    with pytest.raises(ValueError, match="crossfade_frames"):
        model.stream(window_frames=8, crossfade_frames=8)
    stream = model.stream()
    assert isinstance(stream, Stream)
    with pytest.raises(ValueError, match="mono float"):
        model.stream().push(np.zeros(100, dtype=np.int16))
    stream.push(np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="same rank"):
        stream.push(np.zeros((2, 100), dtype=np.float32))
    stream.flush()
    assert stream.flush().shape == (0,)
    with pytest.raises(RuntimeError, match="flushed"):
        stream.push(np.zeros(10, dtype=np.float32))


@pytest.mark.parametrize(
    "audio,kwargs",
    [
        (np.zeros(10), {}),
        (np.zeros(10), {"sample_rate": 0}),
        (np.array([]), {"sample_rate": SR}),
        (np.array([float("nan")]), {"sample_rate": SR}),
        (np.zeros((2, 2, 2)), {"sample_rate": SR}),
        (np.zeros(100), {"sample_rate": SR, "chunk_seconds": 0}),
        (np.zeros(100), {"sample_rate": SR, "overlap_seconds": -1}),
        (np.zeros(100), {"sample_rate": SR, "chunk_seconds": float("nan")}),
        (None, {"sample_rate": SR}),
    ],
)
def test_invalid_inputs(audio, kwargs):
    with pytest.raises(ValueError):
        tiny().generate(audio, **kwargs)


@pytest.mark.parametrize("length", [1, 31, 32, 33])
def test_short_silent_inputs_are_finite(length):
    output = tiny().generate(np.zeros(length), sample_rate=SR)
    assert output.audio.shape == (length,)
    assert bool(mx.all(mx.isfinite(output.audio)))
