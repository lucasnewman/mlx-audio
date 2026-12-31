"""Small deterministic tests; no checkpoint downloads or reference packages."""

import json
import os
import struct
import subprocess
import sys
from dataclasses import asdict
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mlx_audio.audio_io import write
from mlx_audio.tts.models.zonos3 import gdn_kernel
from mlx_audio.tts.models.zonos3_small import prompt as layouts
from mlx_audio.tts.models.zonos3_small import tags
from mlx_audio.tts.models.zonos3_small.config import (
    AUDIO_PAD,
    EOA,
    N_CODEBOOKS,
    SAMPLE_RATE,
    TEXT_PAD,
    TOKENS,
    LMConfig,
    ModelConfig,
    pause_bucket,
)
from mlx_audio.tts.models.zonos3_small.context import ContextCompressor, WaveEncoder
from mlx_audio.tts.models.zonos3_small.convert import Source, expert_matrix, lm_name
from mlx_audio.tts.models.zonos3_small.generation import AudioSpan, sample_text
from mlx_audio.tts.models.zonos3_small.lm import (
    ExpertMatrix,
    GatedDeltaNet,
    LMState,
    Zonos3SmallLM,
)
from mlx_audio.tts.models.zonos3_small.model import Model
from mlx_audio.tts.models.zonos3_small.text import allowed_text_ids
from mlx_audio.tts.utils import get_model_and_args
from mlx_audio.utils import get_model_name_parts

TINY = LMConfig(
    n_layers=8,
    dim=512,
    head_dim=32,
    n_heads=4,
    n_kv_heads=2,
    moe_n_experts=4,
    moe_router_topk=2,
    text_vocab=60,
    gdn_inner_dim=64,
    gdn_head_dim=32,
    gdn_v_heads=4,
    refcomp_latent_dim=16,
    refcomp_enc_dim=64,
    refcomp_enc_layers=2,
    refcomp_enc_head_dim=16,
    max_seqlen=512,
)


class FakeTokenizer:
    """One id per character."""

    def chat_text_ids(self, text):
        return [100 + ord(ch) for ch in text]


def randomize(module, seed=0):
    keys = iter(mx.random.split(mx.random.key(seed), 2000))

    def value(name, p):
        if p.dtype == mx.uint32:
            return mx.random.randint(0, 2**31 - 1, p.shape, key=next(keys)).astype(
                p.dtype
            )
        if p.dtype == mx.uint8:  # e4m3 exponents around 2**-3
            return mx.random.randint(24, 40, p.shape, key=next(keys)).astype(p.dtype)
        scale = 1.0 if p.ndim == 1 else p.shape[-1] ** -0.5
        if name.endswith("scales"):
            scale = 1e-3
        noise = mx.random.normal(p.shape, key=next(keys)) * scale
        return (1 + 0.1 * noise if p.ndim == 1 else noise).astype(p.dtype)

    flat = [(k, value(k, p)) for k, p in tree_flatten(module.parameters())]
    module.update(tree_unflatten(flat))
    return module


@pytest.mark.parametrize(
    "name", ["zonos3_small", "zonos3_small_nvfp4", "ZONOS3-Small-nvfp4"]
)
def test_small_config_takes_precedence_over_mini_name(name):
    arch, kind = get_model_and_args(
        ModelConfig().model_type, get_model_name_parts(name)
    )
    assert arch.Model is Model
    assert kind == "zonos3_small"


@pytest.mark.parametrize("experts", ["nvfp4", "q8", "bf16"])
def test_incremental_decoding_matches_a_full_pass(experts):
    # MLX reads this flag at startup. Keep full and incremental GPU products
    # at the same precision without changing other tests or relaxing tolerances.
    code = (
        "from mlx_audio.tts.tests.test_zonos3_small import _check_incremental_decoding\n"
        f"_check_incremental_decoding({experts!r})"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "MLX_ENABLE_TF32": "0"},
        check=True,
    )


def _check_incremental_decoding(experts):
    lm = randomize(Zonos3SmallLM(TINY, experts))
    n = 20
    tokens = mx.random.randint(0, 60, (n, N_CODEBOOKS + 1), key=mx.random.key(1))
    context = mx.array([2, 3]), mx.random.normal((2, TINY.dim), key=mx.random.key(2))
    full = lm.hidden(tokens, LMState(), context)
    state = LMState()
    parts = [lm.hidden(tokens[:9], state, context), lm.hidden(tokens[9:14], state)]
    parts += [lm.hidden(tokens[i : i + 1], state) for i in range(14, n)]
    assert state.position == n
    # dense bf16 experts round differently in sorted and single-row products
    atol = 0.1 if experts == "bf16" else 2e-3
    np.testing.assert_allclose(mx.concatenate(parts), full, atol=atol)
    assert lm.audio_logits(full).shape == (n, N_CODEBOOKS, TINY.audio_vocab)
    assert lm.text_logits(full).shape == (n, TINY.text_vocab)
    without = lm.hidden(tokens, LMState())
    np.testing.assert_allclose(without[:2], full[:2], atol=atol)
    assert mx.abs(without[2:4] - full[2:4]).max() > 0.1


def test_grouped_gdn_prefill_without_metal_matches_decode(monkeypatch):
    monkeypatch.setattr(gdn_kernel, "_metal_kernel", lambda: None)
    with mx.stream(mx.cpu):
        layer = randomize(GatedDeltaNet(TINY))
        x = mx.random.normal((5, TINY.dim), key=mx.random.key(1))
        full, steps = LMState(), LMState()
        expected = mx.concatenate([layer(row[None], 0, steps) for row in x])
        actual = layer(x, 0, full)
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        np.testing.assert_allclose(full.gdn[0], steps.gdn[0], atol=1e-5)


def test_key_and_value_caches_are_separate():
    lm = randomize(Zonos3SmallLM(TINY, "bf16"))
    state = LMState()
    lm.hidden(mx.zeros((3, N_CODEBOOKS + 1), mx.int32), state)
    keys, values = state.kv[3]
    assert mx.abs(keys[:, :, :3] - values[:, :, :3]).max() > 0


def test_context_limit():
    lm = Zonos3SmallLM(TINY, "bf16")
    with pytest.raises(ValueError, match="context"):
        lm.hidden(mx.zeros((513, N_CODEBOOKS + 1), mx.int32), LMState())


def write_safetensors(path, tensors):
    header, blobs, offset = {}, [], 0
    for name, (dtype, array) in tensors.items():
        blob = array.tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def apply_expert_matrix(arrays, fmt, shape, x):
    m = ExpertMatrix(*shape, fmt)
    m.load_weights(list(arrays.items()), strict=True)
    ids = mx.arange(shape[0])
    return np.array(m(mx.array(x)[:, None], ids, True))[:, 0]


def test_released_nvfp4_codes_are_kept_exactly(tmp_path):
    experts, rows, cols = 3, 8, 32
    rng = np.random.default_rng(0)
    packed = rng.integers(0, 256, (experts, rows, cols // 2), np.uint8)
    scales = rng.integers(1, 0x70, (experts, rows, cols // 16), np.uint8)
    total = rng.uniform(0.01, 0.1, experts).astype(np.float32)
    path = tmp_path / "x.safetensors"
    write_safetensors(
        path,
        {
            "l1.w2.packed": ("U8", packed),
            "l1.w2.block_scale": ("F8_E4M3", scales),
            "l1.w2.global_scale": ("F32", total),
        },
    )
    # e2m1 codes, even column in the low nibble; e4m3 block scales
    magnitude = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    values = np.concatenate([magnitude, -magnitude])
    dense = np.stack([values[packed & 15], values[packed >> 4]], -1)
    exponent, mantissa = (scales >> 3) & 15, scales & 7
    block = np.where(
        exponent == 0,
        mantissa / 8 * 2.0**-6,
        (1 + mantissa / 8) * 2.0 ** (exponent.astype(np.float32) - 7),
    )
    dense = dense.reshape(experts, rows, cols) * np.repeat(block, 16, -1)
    dense *= total[:, None, None]
    arrays = expert_matrix(Source(path), "l1.w2", "nvfp4")
    x = rng.standard_normal((experts, cols)).astype(np.float32)
    got = apply_expert_matrix(arrays, "nvfp4", (experts, rows, cols), x)
    np.testing.assert_allclose(got, np.einsum("erc,ec->er", dense, x), rtol=1e-4)


def test_released_int8_codes_are_kept_exactly(tmp_path):
    experts, rows, cols = 2, 4, 256
    rng = np.random.default_rng(0)
    q = rng.integers(-127, 128, (experts, rows, cols)).astype(np.int8)
    s = rng.uniform(1e-3, 1e-2, (experts, rows)).astype(np.float32)
    path = tmp_path / "x.safetensors"
    write_safetensors(path, {"l1.w13.q": ("I8", q), "l1.w13.s": ("F32", s)})
    arrays = expert_matrix(Source(path), "l1.w13", "q8")
    codes = np.array(arrays["weight"]).view(np.uint8).astype(np.int32) - 128
    np.testing.assert_array_equal(codes, q)
    x = rng.standard_normal((experts, cols)).astype(np.float32)
    got = apply_expert_matrix(arrays, "q8", (experts, rows, cols), x)
    want = np.einsum("erc,ec->er", q * s[..., None], x)
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_lm_names():
    assert lm_name("emb.audio0") == "lm.embed_audio0.weight"
    assert lm_name("l12.latent_up") == "lm.layers.12.ffn.out_proj.weight"


def test_compressor_groups_frames():
    compressor = randomize(ContextCompressor(TINY))
    latents = mx.random.normal((11, 16), key=mx.random.key(0))
    assert compressor(latents, 2).shape == (6, TINY.dim)
    assert compressor(latents, 4).shape == (3, TINY.dim)
    grouped = compressor._group(latents, 4)
    np.testing.assert_array_equal(grouped[1, 16:32], latents[5])
    assert mx.abs(grouped[2, 48:]).max() == 0


def test_transcription_limit_is_checked_before_encoding(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "mlx_audio.tts.models.zonos3_small.model.MAX_TRANSCRIBE_SECONDS", 1.0
    )
    model = Model(ModelConfig(lm=asdict(TINY), wave_encoder={"stages": []}))
    model._tokenizer = FakeTokenizer()
    model.wave_encoder = Mock(return_value=mx.zeros((16, TINY.refcomp_latent_dim)))
    pcm = np.zeros(SAMPLE_RATE + 1, np.float32)
    path = tmp_path / "long.wav"
    write(path, pcm, SAMPLE_RATE)
    with pytest.raises(ValueError, match="at most 1 s"):
        model.transcribe(pcm)
    with pytest.raises(ValueError, match="at most 1 s"):
        model.translate(path)
    model.wave_encoder.assert_not_called()

    model.wave_encoder.return_value = mx.zeros((15, TINY.refcomp_latent_dim))
    with patch.object(Model, "_answer"):
        model.transcribe(pcm[:-1])
    model.wave_encoder.assert_called_once()

    # Voice references still clip to the requested duration.
    model.encode_audio(pcm, max_seconds=1.0)
    assert model.wave_encoder.call_args.args[0].shape == (SAMPLE_RATE,)


def test_wave_encoder_frame_count():
    stage = dict(width=32, ffn=32, heads=2, context=8, layers=1)
    spec = {
        "sample_rate": 44100,
        "internal_sample_rate": 44160,
        "frame_samples": 2940,
        "internal_frame_samples": 2944,
        "patch_samples": 92,
        "lookahead": 2,
        "resample": {"lowpass_filter_width": 16, "rolloff": 0.99},
        "stages": [
            {**stage, "input_width": 92, "output_width": 4, "merge_after": 32},
            {**stage, "input_width": 128, "output_width": 16, "merge_after": 1},
        ],
    }
    encoder = randomize(WaveEncoder(spec))
    assert encoder(mx.ones(2940 * 3 + 1)).shape == (4, 16)


def test_stream_timing_includes_prefill_only_in_first_chunk():
    model = Model(ModelConfig(lm=asdict(TINY), wave_encoder={"stages": []}))
    model._tokenizer = FakeTokenizer()
    model.lm.hidden = Mock(return_value=mx.zeros((1, TINY.dim)))
    model.lm.audio_logits = Mock()
    model._decoder = Mock()
    model._decoder.output_gain.return_value = 1.0
    codec = model._decoder.stream.return_value
    codec.decode.side_effect = lambda codes: np.zeros(len(codes) * 2940, np.float32)
    codec.flush.return_value = np.zeros(0, np.float32)
    # Three frames yield a two-frame chunk and a one-frame final chunk.
    rows = [
        [EOA if step - c == 3 else 1 for c in range(N_CODEBOOKS)]
        for step in range(3 + N_CODEBOOKS)
    ]
    with (
        patch.object(AudioSpan, "sample", side_effect=rows),
        patch("mlx_audio.tts.models.zonos3_small.model.time") as clock,
    ):
        clock.perf_counter.side_effect = [0, 0.125, 0.25, 10, 10.5]
        results = list(model.generate("Hello", stream=True, streaming_interval=2 / 15))

    assert [r.processing_time_seconds for r in results] == [0.25, 0.5]
    assert [r.samples for r in results] == [5880, 2940]
    assert results[1].audio_samples["samples-per-sec"] == 5880
    assert results[1].prompt["time"] == 0.125


def test_audio_span_aligns_the_delay_pattern():
    span, out = AudioSpan(max_frames=50), []
    frames = 4
    for j in range(frames + N_CODEBOOKS):
        row = [
            10 * (j - c) + c if 0 <= j - c < frames else (EOA if j - c == frames else 7)
            for c in range(N_CODEBOOKS)
        ]
        out.append(span.push(row))
        assert span.complete == (j == frames + N_CODEBOOKS - 1)
    codes = np.concatenate(out)
    want = 10 * np.arange(frames)[:, None] + np.arange(N_CODEBOOKS)
    np.testing.assert_array_equal(codes, want)
    assert span.end == frames and not span.hit_limit


def test_audio_span_limit_and_sampling_masks():
    span = AudioSpan(max_frames=2)
    logits = mx.zeros((N_CODEBOOKS, 4098)).at[:, EOA].add(5).at[:, AUDIO_PAD].add(9)
    rows = []
    while not span.complete:
        row = span.sample(logits, [], None, temperature=0.0)
        rows.append(row)
        span.push(row)
    assert EOA not in rows[0]  # not before frame 1 of any codebook
    assert rows[1][0] == EOA
    assert all(AUDIO_PAD not in row for row in rows)

    span = AudioSpan(max_frames=2)
    while not span.complete:
        span.push(span.sample(mx.zeros((N_CODEBOOKS, 4098)), [], None, temperature=0.0))
    assert span.end == 2 and span.hit_limit


def test_text_sampling_respects_the_mask():
    allowed = mx.array(allowed_text_ids("PLAIN"))
    logits = mx.zeros(TEXT_PAD).at[TOKENS["speaker:1"]].add(9).at[500].add(3)
    assert sample_text(logits, allowed, None) == 500
    transcript = mx.array(allowed_text_ids("TRANSCRIPT"))
    assert sample_text(logits, transcript, None) == TOKENS["speaker:1"]
    key = mx.random.key(0)
    assert sample_text(logits, allowed, key, temperature=1.0, top_k=1) == 500


def test_text_sampling_normalizes_top_k_before_top_p():
    # The leading token has 45% of the full mass, but 60% of the top two.
    logits = mx.log(mx.array([0.30, 0.25, 0.45]))
    allowed = mx.array([True, True, True])
    for seed in range(10):
        token = sample_text(
            logits, allowed, mx.random.key(seed), temperature=1.0, top_k=2, top_p=0.5
        )
        assert token == 2


def test_tts_prompt_orders_voices_by_appearance():
    tok = FakeTokenizer()
    a, b = (layouts.Voice(mx.full((5, 4), v), None) for v in (1.0, 2.0))
    parts, turns = layouts.tts(tok, "[speaker:2] Hi. [speaker:1] Yo.", [a, b], ["x"])
    clips = [p for p in parts if isinstance(p, layouts.Audio)]
    assert [c.latents[0, 0].item() for c in clips] == [2.0, 1.0]
    assert turns[0][1] == "[speaker:1] Hi. [speaker:2] Yo." and len(turns) == 1
    rows, index = layouts.build_rows(parts)
    assert [(r, len(c)) for r, c in index] == [(4, 3), (9, 3)]
    assert rows[4:7, -1].tolist() == [TEXT_PAD] * 3
    assert rows[-1].tolist() == [AUDIO_PAD] * N_CODEBOOKS + [TOKENS["audio"]]


def test_pause_tags_split_speaker_turns():
    tok = FakeTokenizer()
    parts, turns = layouts.tts(tok, "[speaker:1] A.[pause:1] B. [speaker:2] C.")
    assert parts[0][-1] == TOKENS["pauses"]
    assert [t for _, t in turns] == ["A.[pause:1] B.", "C."]
    assert turns[1][0][:2] == [TOKENS["user"], TOKENS["speaker:2"]]
    with pytest.raises(ValueError, match="open with a label"):
        layouts.tts(tok, "Hm. [speaker:1] A.[pause:1] B.")
    assert pause_bucket(0.2) is None and pause_bucket(0.35) == 1
    assert layouts.drop_short_pauses("Ok [pause:0.2] go") == "Ok go"


def test_text_preparation():
    assert tags.normalize("Oh [laughs] **no** <sigh>") == "Oh [Laughter] no [Sigh]"
    assert layouts.drop_enclosing_quote("“Hi.”") == "Hi."
