# Copyright © 2026 Neywa Labs Inc.

"""Loop recurrence, cache isolation, conditioning and streaming seam regressions."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_audio.music.models.ace_music import LoopConfig
from mlx_audio.music.models.ace_music import Model as Pipeline
from mlx_audio.music.models.ace_music.conditions import Condition, format_condition
from mlx_audio.music.models.ace_music.config import GenerationRequest
from mlx_audio.music.models.ace_music.dit import _refiner_constants
from mlx_audio.music.models.ace_music.language import (
    Boundary,
    Head,
    Model,
    ModelArgs,
    _Loop,
)
from mlx_audio.music.models.ace_music.prompting import (
    build_chat_prompt,
    code_generation_budget,
    parse_cot_metadata,
    prepare_user_prompt,
    replace_cot_duration,
)
from mlx_audio.music.models.ace_music.sampling import (
    make_logits_processor,
    truncate_probs,
)
from mlx_audio.music.models.ace_music.solver import ab3
from mlx_audio.music.models.ace_music.timeline import SAMPLES_PER_FRAME, Timeline


class TestAceMusic(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        loop = self.path / "loop"
        loop.mkdir()
        (loop / "config.json").write_text(
            json.dumps(
                {
                    "layout": [4, 4, 4],
                    "depth": 2,
                    "injection": "orthoinj",
                    "ortho_eps": 1e-6,
                }
            )
        )
        mx.save_safetensors(
            str(loop / "weights.safetensors"),
            {
                "projection.weight": mx.random.normal((32, 32)) * 0.1,
                "dt_bias": mx.array(0.1),
                "log_a": mx.array(0.0),
            },
        )
        mx.save_safetensors(
            str(loop / "initial_state.safetensors"),
            {
                "initial_state": mx.random.normal((32, 32)).astype(mx.bfloat16),
            },
        )

    def model(self, depth=2):
        args = ModelArgs(
            model_type="qwen3_5",
            checkpoint=str(self.path),
            loop_depth=depth,
            text_config={
                "model_type": "qwen3_5_text",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 12,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 128,
                "tie_word_embeddings": True,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "full_attention_interval": 4,
                "partial_rotary_factor": 0.5,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
            },
        )
        model = Model(args)
        model._expand()
        model.eval()
        return model

    def test_logical_visits_share_weights_but_not_caches(self):
        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                model = self.model(depth)
                self.assertEqual(len(model.layers), 8 + 4 * depth)
                if depth > 1:
                    self.assertIs(model.layers[4].layer, model.layers[8].layer)
                    self.assertIs(model.layers[5], model.layers[9])
                caches = model.make_cache()
                self.assertEqual(len({id(c) for c in caches}), len(caches))
                with self.assertRaises(RuntimeError):
                    model._expand()

    def test_chunked_and_token_decoding_match_full_forward(self):
        # Compare cache state without TF32 differences between GEMM and GEMV.
        self.enterContext(mx.stream(mx.cpu))
        tokens = mx.array([[1, 5, 3, 8, 2, 6]])
        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                model = self.model(depth)
                full = model(tokens)
                mx.eval(full)
                cache = model.make_cache()
                parts = [model(tokens[:, :3], cache=cache)]
                parts.extend(
                    model(tokens[:, i : i + 1], cache=cache) for i in range(3, 6)
                )
                actual = mx.concatenate(parts, axis=1)
                mx.eval(actual)
                np.testing.assert_allclose(
                    np.asarray(actual), np.asarray(full), atol=2e-4, rtol=2e-4
                )
                self.assertEqual(cache[3].offset, 6)
                # A fresh call must not inherit the previous request's position or write vector.
                np.testing.assert_allclose(
                    np.asarray(model(tokens)),
                    np.asarray(full),
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_shared_generation_matches_manual_decode(self):
        from mlx_audio.lm.generate import generate_step

        model = self.model()
        model.set_head(allow=[1, 3, 7])
        prompt = mx.array([[1, 5, 3, 8, 2, 6]])
        cache = model.make_cache()
        expected = []
        inputs = prompt
        for _ in range(4):
            token = model(inputs, cache=cache)[:, -1].argmax(-1)
            expected.append(token.item())
            inputs = token[:, None]
        for chunk_size in (2, 6):
            with self.subTest(prefill_step_size=chunk_size):
                actual = [
                    token
                    for token, _ in generate_step(
                        prompt[0],
                        model,
                        max_tokens=4,
                        prefill_step_size=chunk_size,
                    )
                ]
                self.assertEqual(actual, expected)
                self.assertTrue(set(actual) <= {1, 3, 7})

    def test_music_sampling_is_independent_of_caller_rng(self):
        pipeline = Pipeline.__new__(Pipeline)
        nn.Module.__init__(pipeline)
        pipeline.language_model = self.model()
        pipeline.tokenizer = SimpleNamespace(encode=lambda *a, **kw: [0, 1, 2])
        pipeline.first, pipeline.last, pipeline.stops = 0, 63, set()

        def sample(seed, interrupt=False):
            iterator = pipeline._sample("piano", "music", seed=seed, limit=17)
            prefix = [next(iterator) for _ in range(6)]
            if interrupt:
                mx.eval(mx.random.uniform())
            return prefix + list(iterator)

        expected = sample(47)
        self.assertEqual(sample(47, interrupt=True), expected)
        self.assertNotEqual(sample(48), expected)
        mx.random.seed(99)
        control = mx.random.uniform().item()
        mx.random.seed(99)
        sample(47)
        self.assertEqual(mx.random.uniform().item(), control)

    def test_orthogonal_boundary_against_numpy(self):
        # Match NumPy's FP32 matrix product even on GPUs that use TF32.
        self.enterContext(mx.stream(mx.cpu))

        class Identity(nn.Module):
            def __call__(self, x, mask=None, cache=None):
                return x

        loop = _Loop(32, self.path / "loop")
        loop.start = 2
        hidden = mx.random.normal((1, 3, 32))
        actual = Boundary(Identity(), loop, first=True)(hidden)
        mx.eval(actual)
        write = (
            np.asarray(hidden)
            @ np.asarray(loop.projection.astype(mx.float32)).T
            * np.asarray(loop.scale.astype(mx.float32))
        )
        # Retention is rounded in BF16 before FP32 orthogonalization, as in the released model.
        retained = np.asarray((loop.initial[2:5] * loop.decay).astype(mx.float32))[None]
        coefficient = (retained * write).sum(-1, keepdims=True) / (
            (write * write).sum(-1, keepdims=True) + loop.ortho_eps
        )
        projected = (
            mx.array(retained - coefficient * write)
            .astype(mx.bfloat16)
            .astype(mx.float32)
        )
        expected = np.asarray(projected) + write
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-5, rtol=1e-5)

    def test_restricted_head_dense_and_quantized(self):
        for quantized in (False, True):
            table = nn.Embedding(64, 64)
            if quantized:
                table = table.to_quantized(group_size=64, bits=8)
            head = Head(table)
            x = mx.random.normal((1, 2, 64))
            expected = table.as_linear(x)
            head.restrict(allow=[7, 2, 63])
            result = head.as_linear(x)
            np.testing.assert_allclose(
                np.asarray(result[..., [2, 7, 63]]),
                np.asarray(expected[..., [2, 7, 63]]),
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertTrue(bool(mx.all(mx.isneginf(result[..., [0, 3, 62]]))))
            head.restrict()
            np.testing.assert_allclose(
                np.asarray(head.as_linear(x)),
                np.asarray(expected),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_prompt_and_duration_rewrite(self):
        user = prepare_user_prompt("  Quiet piano  ", "[Verse]\r\n")
        self.assertIn("# Lyric\n[Instrumental]", user)
        self.assertIn("conditions:<|im_end|>", build_chat_prompt(user))
        plan = "<think>\nbpm: 80\ncaption: |\n  Piano in a quiet room.\nduration: 120\nlanguage: zxx\n</think>"
        replaced = replace_cot_duration(plan, 12.5, units_per_second=1)
        meta = parse_cot_metadata(replaced)
        self.assertEqual(meta["duration"], 12.5)
        self.assertEqual(meta["caption"], "Piano in a quiet room.")
        self.assertEqual(code_generation_budget(12.5), 312)
        caption, lyrics = format_condition(Condition("Piano", "[Instrumental]", 12.5))
        self.assertIn("duration: 13 seconds", caption)
        self.assertIn("# Languages\nzxx", lyrics)

    def test_missing_and_partial_refiner_fail(self):
        config = {"num_hidden_layers": 24, "hidden_size": 2048}
        with self.assertRaisesRegex(ValueError, "refiner"):
            _refiner_constants({}, config, bidirectional=True)
        with self.assertRaises(ValueError):
            _refiner_constants(
                {"layers.18.refiner_key": mx.zeros((16, 2048))},
                config,
                bidirectional=True,
            )

    def test_streaming_windows_have_no_gap_or_duplicate_samples(self):
        timeline = Timeline()
        total, committed = 850, []
        while (window := timeline.next_window(total, True)) is not None:
            reference = timeline.reference(window)
            latent = np.full((window.end - window.start, 128), 0.5, np.float32)
            latent[: window.locked] = reference[: window.locked]
            n = len(latent) * SAMPLES_PER_FRAME
            audio = np.broadcast_to(
                np.arange(
                    window.start * SAMPLES_PER_FRAME,
                    window.start * SAMPLES_PER_FRAME + n,
                    dtype=np.float32,
                )[:, None],
                (n, 2),
            ).copy()
            begin, pcm = timeline.accept(window, latent, audio)
            self.assertEqual(begin, sum(len(p) for p in committed))
            committed.append(pcm)
        begin, tail = timeline.finish()
        self.assertEqual(begin, sum(len(p) for p in committed))
        committed.append(tail)
        audio = np.concatenate(committed)
        self.assertEqual(len(audio), total * SAMPLES_PER_FRAME)
        np.testing.assert_allclose(
            audio[:, 0], np.arange(len(audio)), atol=0.125, rtol=0
        )

    def test_ab3_integrates_linear_velocity(self):
        result = ab3(
            0.0, [1.0, 0.8, 0.5, 0.0], lambda x, t, i, mid: t, lambda x, v, h: x - h * v
        )
        self.assertAlmostEqual(result, -0.5)

    def test_sampling_matches_numpy_topk_then_nucleus_with_ties(self):
        probs = np.array(
            [
                [0.05, 0.2, 0.2, 0.1, 0.2, 0.2, 0.05],
                [0.4, 0.3, 0.1, 0.1, 0.04, 0.03, 0.03],
            ],
            dtype=np.float32,
        )
        for top_k, top_p in ((3, 1.0), (3, 0.8), (0, 0.9)):
            expected = np.zeros_like(probs)
            for i, row in enumerate(probs):
                order = np.argsort(-row, kind="stable")[: top_k or len(row)]
                ordered = row[order]
                selected = np.cumsum(ordered) - ordered < top_p * ordered.sum()
                expected[i, order[selected]] = (
                    ordered[selected] / ordered[selected].sum()
                )
            np.testing.assert_allclose(
                np.asarray(truncate_probs(mx.array(probs), top_p, top_k)),
                expected,
                atol=1e-7,
            )

    def test_repetition_counts_occurrences_and_excludes_prompt(self):
        process = make_logits_processor(prompt_length=2, penalty=2.0, window=3)
        logits = mx.array([[8, -8, 8, 4]], dtype=mx.bfloat16)
        tokens = mx.array([3, 3, 1, 0, 0])
        # Token 0 appears twice, token 1 once; prompt-only token 3 is untouched.
        np.testing.assert_array_equal(
            np.asarray(process(tokens, logits)), [[2, -16, 8, 4]]
        )
        self.assertEqual(process(tokens[:2], logits).dtype, mx.float32)

    def test_invalid_loop_configuration(self):
        for kwargs in (
            {"depth": 4},
            {"ortho_eps": 0},
            {"layout": (1, 2)},
            {"injection": "unknown"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LoopConfig(**kwargs)


def test_shared_loader_reads_native_components_and_runtime_options(tmp_path):
    from dataclasses import asdict

    from mlx.utils import tree_flatten

    from mlx_audio.music import load

    fixture = TestAceMusic()
    fixture.setUp()
    try:
        expanded = fixture.model()
        args = asdict(expanded.args)
        physical = Model(ModelArgs.from_dict(args))
        root = tmp_path / "renamed-checkpoint"
        lm = root / "lm"
        lm.mkdir(parents=True)
        (root / "config.json").write_text(json.dumps({"model": "ace-music-v1-flash"}))
        (lm / "config.json").write_text(json.dumps(args))
        mx.save_safetensors(
            str(lm / "model.safetensors"), dict(tree_flatten(physical.parameters()))
        )
        for name in (
            "lm/loop/config.json",
            "lm/loop/weights.safetensors",
            "lm/tokenizer.json",
            "dit/config.json",
            "dit/weights.safetensors",
            "dit/tokenizer/tokenizer.json",
            "decoder/config.json",
            "decoder/weights.safetensors",
        ):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with patch.object(
            Pipeline, "post_load_hook", side_effect=lambda model, path: model
        ) as hook:
            loaded = load(root, weight_bits=4, loop_depth=3)
        assert loaded.config.weight_bits == 4
        assert loaded.language_model.args.loop_depth == 3
        assert loaded.language_model.args.checkpoint == str(lm)
        assert hook.call_count == 1
        np.testing.assert_array_equal(
            np.asarray(loaded.language_model.language_model.model.embed_tokens.weight),
            np.asarray(physical.language_model.model.embed_tokens.weight),
        )
        weights = dict(tree_flatten(physical.parameters()))
        weights.pop(next(iter(weights)))
        mx.save_safetensors(str(lm / "model.safetensors"), weights)
        with pytest.raises(ValueError, match="Missing"):
            load(root)
    finally:
        fixture.doCleanups()


def test_remote_loading_selects_only_native_weights(tmp_path):
    from mlx_audio.music import load
    from mlx_audio.music.models.ace_music.config import DOWNLOAD_PATTERNS

    (tmp_path / "config.json").write_text(json.dumps({"model": "ace-music-v1-flash"}))
    with (
        patch(
            "mlx_audio.music.utils.get_model_path", return_value=tmp_path
        ) as download,
        patch("mlx_audio.music.utils.base_load_model") as base,
    ):
        load("renamed/Flash", weight_bits=8, loop_depth=3, revision="pinned")
    assert download.call_args_list[0].kwargs["allow_patterns"] == ["config.json"]
    assert download.call_args_list[1].kwargs["allow_patterns"] == DOWNLOAD_PATTERNS
    assert download.call_args_list[1].kwargs["revision"] == "pinned"
    assert base.call_args.kwargs["weight_bits"] == 8
    assert base.call_args.kwargs["loop_depth"] == 3


def test_generation_returns_standard_contiguous_chunks_and_cancels():
    from mlx_audio.tts.models.base import GenerationResult

    pipeline = Pipeline.__new__(Pipeline)
    nn.Module.__init__(pipeline)
    closed = []

    def chunks(request):
        try:
            yield mx.zeros((1920, 2)), 0, {"seed": request.seed}, False
            yield mx.zeros((1920, 2)), 1920, {"seed": request.seed}, True
        finally:
            closed.append(True)

    pipeline._stream_generate = chunks
    results = list(pipeline.generate("piano", seed=7))
    assert all(isinstance(result, GenerationResult) for result in results)
    assert [r.audio_samples["start_sample"] for r in results] == [0, 1920]
    assert [r.is_final_chunk for r in results] == [False, True]
    assert all(r.sample_rate == 48000 and r.token_count == 1 for r in results)
    assert closed == [True]
    iterator = pipeline.generate("piano")
    next(iterator)
    iterator.close()
    assert closed == [True, True]


def test_cancellation_restores_stage_head():
    calls, closed = [], []
    pipeline = Pipeline.__new__(Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.first, pipeline.last, pipeline.stops = 10, 15, {16}
    pipeline.tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 2])
    pipeline.language_model = SimpleNamespace(
        set_head=lambda **kwargs: calls.append(kwargs)
    )

    def fake_step(*args, **kwargs):
        try:
            yield 10, mx.zeros((17,))
            yield 11, mx.zeros((17,))
        finally:
            closed.append(True)

    with patch("mlx_audio.lm.generate.generate_step", fake_step):
        iterator = pipeline._sample("piano", "music", seed=0, limit=2)
        assert next(iterator) == 10
        iterator.close()
    assert closed == [True]
    assert calls[-1] == {}


def test_generation_rejects_invalid_requests_before_running_models():
    pipeline = Pipeline.__new__(Pipeline)
    nn.Module.__init__(pipeline)
    for options in (
        {"duration": 0},
        {"duration": float("nan")},
        {"steps": 0},
        {"cfg_scale": 0},
        {"seed": -1},
        {"negative_prompt": "noise"},
    ):
        with pytest.raises(ValueError):
            next(pipeline.generate("piano", **options))


PLAN = (
    "<think>\nbpm: 158\ncaption: Solo piano\nduration: 60\n"
    "keyscale: C minor\ntimesignature: 3\n</think>"
)


def planning_pipeline(*responses):
    pipeline = Pipeline.__new__(Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.tokenizer = SimpleNamespace(decode=lambda ids, **kw: ids[0])
    pipeline._sample = Mock(side_effect=[[text] for text in responses])
    return pipeline


@pytest.mark.parametrize(
    "header, expected",
    [
        ("M:6/8\nQ:3/8=60\nK:F#m", (90, "6", "F# minor")),
        ("M:4/4\nQ:1/4=120\nK:Bb", (120, "4", "B♭ major")),
        ("K:Ddor", (158, "3", "C minor")),
    ],
)
def test_supplied_score_conditions_both_models(header, expected):
    score = f"X:1\n{header}\nFGA Bcd |"
    pipeline = planning_pipeline(PLAN)
    prefix, condition, metadata = pipeline._plan(
        GenerationRequest("piano", score=score, duration=4.6)
    )
    assert pipeline._sample.call_count == 1
    assert prefix.endswith(metadata["plan"] + f"\n<abc>\n{score}\n</abc>\n\n")
    plan = parse_cot_metadata(metadata["plan"])
    for fields in (plan, condition):
        assert (fields["bpm"], fields["timesignature"], fields["keyscale"]) == expected
    assert plan["duration"] == condition["duration_seconds"] == 4.6


@pytest.mark.parametrize(
    "partial, kept",
    [
        ('X:1\nK:C\nCDE|GAB:|c2 "A|B" % |', "X:1\nK:C\nCDE|GAB:|"),
        ("K:C\nV:1\nGAB|] % unfinished\nV:2\nAB", "K:C\nV:1\nGAB|]"),
        ('K:C\n% CDEF|\n"Am|G"CDE', None),
        ("X:1\nT:Unfinished |", None),
    ],
)
def test_unclosed_score_keeps_only_complete_bars(partial, kept):
    pipeline = planning_pipeline(PLAN, partial)
    with pytest.warns(RuntimeWarning, match="ABC"):
        prefix, _, metadata = pipeline._plan(
            GenerationRequest("piano", generate_score=True)
        )
    assert metadata["score"] == kept
    if kept:
        assert "use_abc: true" in prefix
        assert prefix.endswith(f"\n<abc>\n{kept}\n</abc>\n\n")
    else:
        assert "use_abc: false" in prefix
        assert "<abc>" not in prefix


def test_closed_score_is_preserved():
    pipeline = planning_pipeline(PLAN, "K:C\nCDE|\n</abc>\nextra")
    prefix, _, metadata = pipeline._plan(
        GenerationRequest("piano", generate_score=True)
    )
    assert metadata["score"] == "K:C\nCDE|"
    assert prefix.endswith("\n<abc>\nK:C\nCDE|\n</abc>\n\n")


def test_invalid_yaml_retries_with_new_seed_and_stops_after_five_attempts():
    invalid = "<think>\ncaption: Piano: reflective and calm\n</think>"
    pipeline = planning_pipeline(invalid, PLAN)
    _, condition, _ = pipeline._plan(GenerationRequest("piano", seed=7))
    assert condition["caption"] == "Solo piano"
    assert [c.kwargs["seed"] for c in pipeline._sample.call_args_list] == [7, 1000010]

    pipeline = planning_pipeline(*([invalid] * 5))
    with pytest.raises(ValueError, match="YAML"):
        pipeline._plan(GenerationRequest("piano"))
    assert pipeline._sample.call_count == 5


def test_duration_budget_floors_only_fractional_frames():
    assert code_generation_budget(4.6) == 115
    assert code_generation_budget(math.nextafter(4.6, 0)) == 114
    assert code_generation_budget(4.639) == 115
    for frames in range(25, 15001):
        assert code_generation_budget(frames / 25) == frames


@pytest.mark.parametrize("total", [768, 875])
def test_stream_metadata_is_independent_across_windows_and_final_tail(total):
    pipeline = planning_pipeline(PLAN)
    pipeline.first, pipeline.last, pipeline.bits = 10, 11, 8
    pipeline._sample.side_effect = [[PLAN], (10 for _ in range(total))]
    pipeline.dit = SimpleNamespace(
        generate=lambda ids, *args, **kwargs: (mx.zeros((len(ids), 128)), None)
    )
    pipeline.decoder = SimpleNamespace(
        decode=lambda latent: mx.zeros((len(latent) * SAMPLES_PER_FRAME, 2))
    )
    stream = pipeline.generate("piano", duration=total / 25)
    first = next(stream)
    before = json.dumps(first.prompt)
    assert len(first.prompt["music_tokens"]) == 768
    (final,) = stream
    assert final.is_final_chunk
    assert json.dumps(first.prompt) == before
    assert final.prompt["music_tokens"] == [0] * total
    assert first.prompt["music_tokens"] is not final.prompt["music_tokens"]
    assert first.prompt["condition"] is not final.prompt["condition"]
