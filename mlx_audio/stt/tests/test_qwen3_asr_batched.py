import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.lm.generate import generate_step
from mlx_audio.lm.sample_utils import apply_top_p, make_logits_processors, make_sampler
from mlx_audio.stt.models.base import STTOutput
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import Qwen3ASRModel, _rope_safe


class _FakeTokenizer:
    eos_token_id = 99
    eos_token_ids = [99]
    unk_token_id = -1

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 98, "<|endoftext|>": 99}.get(token, self.unk_token_id)

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(token_id) for token_id in token_ids)


class _FakeEmbeddings:
    def __call__(self, input_ids):
        return mx.zeros((*input_ids.shape, 1))

    def as_linear(self, hidden_states):
        return mx.zeros((*hidden_states.shape[:2], 128))


class _FakeTextModel:
    def __init__(self):
        self.embed_tokens = _FakeEmbeddings()

    def __call__(self, *, inputs_embeds, cache=None):
        return inputs_embeds


def _make_minimal_model():
    model = Qwen3ASRModel.__new__(Qwen3ASRModel)
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(num_hidden_layers=0),
    )
    model._tokenizer = _FakeTokenizer()
    model._feature_extractor = object()
    model.model = _FakeTextModel()
    model.lm_head = None
    model.get_audio_features = Mock(return_value=mx.zeros((1, 1)))
    model._preprocess_audio = Mock(return_value=(mx.zeros((1, 1)), None, 1))
    model._build_prompt = Mock(return_value=mx.array([[0]]))
    model._build_inputs_embeds = Mock(return_value=mx.zeros((1, 1, 1)))
    model._forward_with_embeds = Mock(return_value=mx.zeros((2, 1, 128)))
    return model


class TestRopeSafe(unittest.TestCase):
    """Regression test for the mx.fast.rope batched single-token bug.

    nn.RoPE on a (B, heads, 1, dim) tensor with B > 1 corrupts every row but
    the first, which silently breaks batched single-token decode. _rope_safe
    must return identical outputs for identical batch rows and match the
    single-row reference exactly.
    """

    def test_batched_single_token_matches_single_row(self):
        rope = nn.RoPE(128, traditional=False, base=1_000_000.0)
        row = mx.random.normal((1, 16, 1, 128))
        batched = mx.concatenate([row, row], axis=0)  # two identical rows

        ref = rope(row, offset=300)
        out = _rope_safe(rope, batched, 300)

        self.assertTrue(mx.allclose(out[0], out[1], rtol=0, atol=1e-6).item())
        self.assertTrue(mx.allclose(out[0], ref[0], rtol=0, atol=1e-6).item())

    def test_multi_token_unchanged(self):
        rope = nn.RoPE(128, traditional=False, base=1_000_000.0)
        x = mx.random.normal((2, 16, 4, 128))
        self.assertTrue(
            mx.allclose(_rope_safe(rope, x, 300), rope(x, offset=300)).item()
        )


class TestTokenLogprobs(unittest.TestCase):
    def test_sequential_scores_follow_selected_tokens_and_language_prefix(self):
        model = _make_minimal_model()
        model._tokenizer.decode = Mock(return_value="language English<asr_text>Hi")
        model.stream_generate = Mock(
            return_value=[(1, mx.array([-0.2, -1.5])), (0, mx.array([-0.5, -0.9]))]
        )
        audio = np.zeros(16000)
        plain = model.generate(audio)
        self.assertNotIn("token_logprobs", plain.segments[0])
        result = model.generate(audio, return_logprobs=True)
        self.assertEqual(result.text, plain.text)
        self.assertEqual(result.text, "Hi")
        segment = result.segments[0]
        self.assertEqual(segment["token_ids"], [1, 0])
        self.assertEqual(segment["token_logprobs"], [-1.5, -0.5])
        self.assertEqual(segment["avg_logprob"], -1.0)
        self.assertEqual(segment["min_logprob"], -1.5)

    def test_reduced_precision_scores_are_normalized_without_resampling(self):
        model = _make_minimal_model()
        for dtype in (mx.float16, mx.bfloat16):
            with self.subTest(dtype=dtype):
                # A large common offset can round the log normalizer to the max.
                logits = mx.array([64, 60], dtype=dtype)
                scores = logits - mx.logsumexp(logits)
                model.stream_generate = Mock(return_value=[(0, scores)])
                result = model.generate(np.zeros(16000), return_logprobs=True)
                self.assertEqual(result.segments[0]["token_ids"], [0])
                self.assertAlmostEqual(
                    result.segments[0]["avg_logprob"], -np.logaddexp(0, -4), places=6
                )

    def test_cpu_scores_include_the_tail_of_a_large_vocabulary(self):
        # Each tail probability is smaller than float32 epsilon, but their
        # combined mass still changes the score of the selected token.
        with mx.stream(mx.cpu):
            model = _make_minimal_model()
            scores = mx.full((151936,), -18, dtype=mx.bfloat16)
            scores[0] = 0
            model.stream_generate = Mock(return_value=[(0, scores)])
            result = model.generate(np.zeros(16000), return_logprobs=True)
            expected = -np.log1p((scores.size - 1) * np.exp(-18))
            self.assertAlmostEqual(
                result.segments[0]["avg_logprob"], expected, places=7
            )

    def test_batch_scores_follow_each_row_until_eos_or_token_limit(self):
        model = _make_minimal_model()
        # Alternate logits across rows and steps. The sampler deliberately
        # picks some non-argmax tokens and runs one step ahead of the output.
        model._eos_token_ids = lambda: {2}
        model.lm_head = lambda hidden: mx.array(
            [[[1.0, 2.0, -100]], [[3.0, 1.0, -100]]]
        )[: hidden.shape[0]]
        model._forward_with_embeds = lambda embeds, cache: mx.array(
            [[[3.0, 0.0, -100]], [[0.0, 4.0, -100]]]
        )[: embeds.shape[0]]
        choices = iter([[0, 1], [1, 2], [0, 0], [2], [0]])
        with patch(
            "mlx_audio.lm.sample_utils.make_sampler",
            return_value=lambda probs: mx.array(next(choices)),
        ):
            result = model.generate(
                np.zeros(48000),
                language="English",
                chunk_duration=1,
                batch_size=2,
                max_tokens=2,
                return_logprobs=True,
            )

        first, second, empty = result.segments
        self.assertEqual(result.generation_tokens, 3)
        self.assertEqual(first["token_ids"], [0, 1])
        self.assertEqual(second["token_ids"], [1])
        np.testing.assert_allclose(
            first["token_logprobs"], -np.logaddexp(0, [1, 3]), rtol=1e-6
        )
        np.testing.assert_allclose(
            second["token_logprobs"], [-np.logaddexp(0, 2)], rtol=1e-6
        )
        self.assertEqual(empty["token_logprobs"], [])
        self.assertIsNone(empty["avg_logprob"])
        self.assertIsNone(empty["min_logprob"])

    def test_streaming_scores_use_low_level_api(self):
        with self.assertRaisesRegex(ValueError, "stream_generate"):
            _make_minimal_model().generate(
                np.zeros(16000), stream=True, return_logprobs=True
            )


class TestBatchedGeneration(unittest.TestCase):
    def make_minimal_model(self):
        return _make_minimal_model()

    def test_batched_generation_caps_each_sequence_and_chunk(self):
        model = self.make_minimal_model()
        model._forward_with_embeds = lambda embeds, cache: mx.zeros(
            (embeds.shape[0], 1, 128)
        )
        steps = []

        def sample(logits):
            steps.append(len(steps))
            step = steps[-1]
            return mx.array(
                [
                    99 if row == 1 and step == 1 else 10 * (row + 1) + step
                    for row in range(logits.shape[0])
                ]
            )

        texts, gen_tokens, prompt_tokens, processed = model._generate_chunks_batched(
            [(np.zeros(4), 0.0), (np.zeros(4), 1.0), (np.zeros(4), 2.0)],
            max_tokens=3,
            sampler=sample,
            logits_processors=None,
            language="en",
            system_prompt=None,
            batch_size=2,
            verbose=False,
        )

        self.assertEqual(texts, ["10 11 12", "20", "14 15 16"])
        self.assertEqual(gen_tokens, [3, 1, 3])
        self.assertEqual(prompt_tokens, [1, 1, 1])
        self.assertEqual(processed, [True, True, True])

    def test_batched_generation_applies_logits_processors_per_row(self):
        model = self.make_minimal_model()
        sampler_outputs = iter(
            [
                mx.array([10, 20]),
                mx.array([11, 21]),
                mx.array([12, 22]),
            ]
        )
        histories = []
        processed_logits = []
        prob_sums = []

        def record_history(tokens, logits):
            histories.append(tokens.tolist())
            return logits + len(histories) * mx.arange(logits.shape[-1])

        def sample(logprobs):
            prob_sums.append(mx.exp(logprobs).sum(axis=-1).tolist())
            processed_logits.append((logprobs[:, 0] - logprobs[:, 1]).tolist())
            return next(sampler_outputs)

        model._generate_chunks_batched(
            [(np.zeros(4), 0.0), (np.zeros(4), 1.0)],
            max_tokens=2,
            sampler=sample,
            logits_processors=[record_history],
            language="en",
            system_prompt=None,
            batch_size=2,
            verbose=False,
        )

        self.assertEqual(
            histories,
            [[0], [0], [0, 10], [0, 20], [0, 10, 11], [0, 20, 21]],
        )
        self.assertEqual(processed_logits, [[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]])
        for row_sums in prob_sums:
            self.assertTrue(
                np.allclose(row_sums, 1.0, atol=1e-4),
                f"sampler input is not normalized log-probs: {row_sums}",
            )

    def test_batched_greedy_preserves_reduced_precision_argmax(self):
        for dtype in (mx.float16, mx.bfloat16):
            with self.subTest(dtype=dtype):
                model = self.make_minimal_model()
                logits = mx.zeros((2, 1, 128), dtype=dtype)
                logits[0, 0, 10] = 0.001
                logits[1, 0, 20] = 0.001
                model.lm_head = lambda hidden: logits
                model._forward_with_embeds = Mock(
                    return_value=mx.roll(logits, shift=1, axis=-1)
                )

                texts, gen_tokens, _, _ = model._generate_chunks_batched(
                    [(np.zeros(4), 0.0), (np.zeros(4), 1.0)],
                    max_tokens=2,
                    sampler=make_sampler(temp=0),
                    logits_processors=None,
                    language="en",
                    system_prompt=None,
                    batch_size=2,
                    verbose=False,
                )

                self.assertEqual(texts, ["10 11", "20 21"])
                self.assertEqual(gen_tokens, [2, 2])

    def test_batched_reduced_precision_nucleus_survives_normalization(self):
        for dtype in (mx.float16, mx.bfloat16):
            with self.subTest(dtype=dtype):
                model = self.make_minimal_model()
                logits = mx.full((2, 1, 128), -mx.inf, dtype=dtype)
                logits[0, 0, 9:13] = mx.array([29, 32, 31, 30], dtype=dtype)
                logits[1, 0, 19:23] = mx.array([29, 32, 31, 30], dtype=dtype)
                model.lm_head = lambda hidden: logits
                model._forward_with_embeds = Mock(
                    return_value=mx.roll(logits, shift=1, axis=-1)
                )
                sampler = make_sampler(temp=0.3, top_p=0.05)

                def sample(logprobs):
                    self.assertTrue(
                        mx.allclose(
                            mx.exp(logprobs).sum(axis=-1),
                            mx.ones(logprobs.shape[:-1]),
                            atol=1e-5,
                        ).item()
                    )
                    filtered = apply_top_p(logprobs, top_p=0.05)
                    self.assertEqual(
                        mx.isfinite(filtered).sum(axis=-1).tolist(), [1, 1]
                    )
                    return sampler(logprobs)

                texts, gen_tokens, _, _ = model._generate_chunks_batched(
                    [(np.zeros(4), 0.0), (np.zeros(4), 1.0)],
                    max_tokens=2,
                    sampler=sample,
                    logits_processors=None,
                    language="en",
                    system_prompt=None,
                    batch_size=2,
                    verbose=False,
                )

                self.assertEqual(texts, ["10 11", "20 21"])
                self.assertEqual(gen_tokens, [2, 2])

    def test_batched_repetition_penalty_matches_single_generation(self):
        model = self.make_minimal_model()
        prompts = [mx.array([10, 7]), mx.array([20, 7])]
        model._build_prompt = Mock(side_effect=[prompt[None] for prompt in prompts])
        model._build_inputs_embeds = Mock(return_value=mx.zeros((1, 2, 1)))
        logits = mx.full((128,), -4.0)
        logits[10], logits[20] = 2.0, 1.5
        model.lm_head = lambda hidden: mx.broadcast_to(logits, (*hidden.shape[:2], 128))
        model._forward_with_embeds = lambda embeds, cache: model.lm_head(embeds)
        processors = make_logits_processors(repetition_penalty=2.0)

        expected = [
            list(
                generate_step(
                    prompt,
                    model,
                    input_embeddings=mx.zeros((2, 1)),
                    prompt_cache=[],
                    max_tokens=1,
                    logits_processors=processors,
                )
            )[0][0]
            for prompt in prompts
        ]
        texts, gen_tokens, _, _ = model._generate_chunks_batched(
            [(np.zeros(4), 0.0), (np.zeros(4), 1.0)],
            max_tokens=1,
            sampler=lambda values: mx.argmax(values, axis=-1),
            logits_processors=processors,
            language="en",
            system_prompt=None,
            batch_size=2,
            verbose=False,
        )

        self.assertEqual(expected, [20, 10])
        self.assertEqual(texts, [str(token) for token in expected])
        self.assertEqual(gen_tokens, [1, 1])

    def test_generate_rejects_invalid_batch_size(self):
        model = self.make_minimal_model()

        with self.assertRaisesRegex(ValueError, "batch_size"):
            model.generate(np.zeros(16000), batch_size=0)

    def test_generate_uses_batched_path_for_multiple_chunks(self):
        model = self.make_minimal_model()
        model._generate_chunks_batched = Mock(
            return_value=(["first", "second"], [1, 1], [5, 5], [True, True])
        )

        out = model.generate(
            np.zeros(32000),
            batch_size=2,
            max_tokens=2,
            chunk_duration=1,
            min_chunk_duration=1,
            language="en",
        )

        self.assertEqual(out.text, "first second")
        self.assertEqual(out.generation_tokens, 2)
        self.assertEqual(len(out.segments), 2)
        model._generate_chunks_batched.assert_called_once()
        self.assertIsNone(
            model._generate_chunks_batched.call_args.kwargs["logits_processors"]
        )


class TestStreamingTimestamps(unittest.TestCase):
    def make_minimal_model(self):
        model = Qwen3ASRModel.__new__(Qwen3ASRModel)
        model._tokenizer = _FakeTokenizer()
        model._feature_extractor = object()
        model._preprocess_audio = Mock(return_value=(mx.zeros((1, 1)), None, 1))
        model._build_prompt = Mock(return_value=mx.array([[0]]))

        def stream_generate(*args, **kwargs):
            yield mx.array(10), mx.zeros((1,))
            yield mx.array(11), mx.zeros((1,))

        model.stream_generate = stream_generate
        return model

    def test_partial_tokens_are_untimed_for_any_generation_budget(self):
        model = self.make_minimal_model()
        audio = np.zeros(16000, dtype=np.float32)

        for max_tokens in (64, 8192):
            results = list(
                model.stream_transcribe(
                    audio,
                    max_tokens=max_tokens,
                    language="English",
                )
            )

            self.assertEqual([result.text for result in results], ["10", " 11", ""])
            self.assertIsNone(results[0].start_time)
            self.assertIsNone(results[0].end_time)
            self.assertIsNone(results[1].start_time)
            self.assertIsNone(results[1].end_time)
            self.assertEqual(results[2].start_time, 0.0)
            self.assertEqual(results[2].end_time, 1.0)
            self.assertEqual(results[2].generation_tokens, 2)

    def test_finalized_text_is_untimed(self):
        model = self.make_minimal_model()
        model._tokenizer.clean_up_tokenization_spaces = True
        pieces = {10: "Hello ", 11: "world "}
        model._tokenizer.decode = lambda ids, skip_special_tokens=True: "".join(
            pieces[int(token)] for token in ids
        )

        results = list(model.stream_transcribe(np.zeros(16000), language="English"))

        self.assertEqual("".join(result.text for result in results), "Hello world ")
        self.assertEqual(results[-2].text, " ")
        for result in results[:-1]:
            self.assertIsNone(result.start_time)
            self.assertIsNone(result.end_time)
        self.assertEqual((results[-1].start_time, results[-1].end_time), (0.0, 1.0))
        self.assertTrue(results[-1].is_final)

    def test_short_audio_boundary_uses_unpadded_duration(self):
        model = self.make_minimal_model()

        results = list(
            model.stream_transcribe(
                np.zeros(3200, dtype=np.float32),
                max_tokens=64,
                min_chunk_duration=1.0,
                language="English",
            )
        )

        self.assertEqual(results[-1].start_time, 0.0)
        self.assertEqual(results[-1].end_time, 0.2)


class TestChunkDurations(unittest.TestCase):
    def _run(self, audio, mode, min_duration=1.0, chunks=None, processed=None):
        model = _make_minimal_model()
        inference_lengths = []

        def single(chunk_audio, **kwargs):
            inference_lengths.append(len(chunk_audio))
            return "text", 1, 1

        def batched(chunk_audio, **kwargs):
            inference_lengths.extend(len(chunk) for chunk, _ in chunk_audio)
            count = len(chunk_audio)
            flags = [True] * count if processed is None else processed
            return ["text"] * count, [1] * count, [1] * count, flags

        def streaming(chunk_audio, **kwargs):
            inference_lengths.append(len(chunk_audio))
            yield mx.array(10), None

        model._generate_single_chunk = single
        model._generate_chunks_batched = batched
        model.stream_generate = streaming

        def generate():
            result = model.generate(
                audio,
                language="English",
                max_tokens=64,
                batch_size=2 if mode == "batched" else 1,
                stream=mode == "streaming",
                chunk_duration=1.0,
                min_chunk_duration=min_duration,
            )
            if mode == "streaming":
                return [
                    (event.start_time, event.end_time)
                    for event in result
                    if not event.text
                ]
            return [(segment["start"], segment["end"]) for segment in result.segments]

        if chunks is None:
            bounds = generate()
        else:
            with patch(
                "mlx_audio.stt.models.qwen3_asr.qwen3_asr.split_audio_into_chunks",
                return_value=chunks,
            ):
                bounds = generate()
        return bounds, inference_lengths

    def test_short_clip_duration_preserves_inference_padding(self):
        cases = (
            (np.zeros(1), 1 / 16000),
            (np.zeros(160), 0.01),
            (np.zeros((160, 2)), 0.01),
            (np.zeros((2, 160)), 0.01),
        )
        for mode in ("sequential", "batched", "streaming"):
            for audio, duration in cases:
                with self.subTest(mode=mode, shape=audio.shape):
                    bounds, lengths = self._run(audio, mode)
                    self.assertEqual(bounds, [(0.0, duration)])
                    self.assertEqual(lengths, [16000])

    def test_final_chunk_duration_excludes_padding(self):
        for mode in ("sequential", "batched", "streaming"):
            with self.subTest(mode=mode):
                bounds, lengths = self._run(np.zeros(32160), mode)
                self.assertEqual(bounds, [(0.0, 1.0), (1.0, 2.0), (2.0, 2.01)])
                self.assertEqual(lengths, [16000, 16000, 16000])

    def test_nonfinal_chunk_durations_exclude_padding(self):
        for mode in ("sequential", "batched", "streaming"):
            with self.subTest(mode=mode):
                bounds, lengths = self._run(np.zeros(64000), mode, min_duration=2.0)
                self.assertEqual(
                    bounds, [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]
                )
                self.assertEqual(lengths, [32000, 32000, 32000, 32000])

    def test_chunk_extents_follow_nonuniform_original_offsets(self):
        chunks = [(np.zeros(32000), offset) for offset in (0.0, 0.7, 1.9)]
        for mode in ("sequential", "batched", "streaming"):
            with self.subTest(mode=mode):
                bounds, lengths = self._run(np.zeros(43200), mode, chunks=chunks)
                self.assertEqual(bounds, [(0.0, 0.7), (0.7, 1.9), (1.9, 2.7)])
                self.assertEqual(lengths, [32000, 32000, 32000])

    def test_unprocessed_batch_chunks_keep_their_own_bounds(self):
        bounds, _ = self._run(np.zeros(32160), "batched", processed=[True, False, True])
        self.assertEqual(bounds, [(0.0, 1.0), (2.0, 2.01)])


class TestPerChunkTokenBudget(unittest.TestCase):
    def test_sequential_chunks_each_get_max_tokens(self):
        model = _make_minimal_model()
        budgets = []

        def single(chunk_audio, **kwargs):
            budgets.append(kwargs["max_tokens"])
            return "text", 1, kwargs["max_tokens"]

        model._generate_single_chunk = single

        out = model.generate(
            np.zeros(48000),
            max_tokens=2,
            chunk_duration=1,
            min_chunk_duration=1,
            language="English",
        )

        self.assertEqual(budgets, [2, 2, 2])
        self.assertEqual(out.text, "text text text")
        self.assertEqual(out.generation_tokens, 6)

    def test_streaming_chunks_each_get_max_tokens(self):
        model = _make_minimal_model()

        def stream_generate(chunk_audio, **kwargs):
            for _ in range(kwargs["max_tokens"]):
                yield mx.array(10), None

        model.stream_generate = stream_generate

        results = list(
            model.stream_transcribe(
                np.zeros(48000),
                max_tokens=2,
                chunk_duration=1,
                min_chunk_duration=1,
                language="English",
            )
        )

        chunk_ends = [result for result in results if not result.text]
        self.assertEqual(
            [(result.start_time, result.is_final) for result in chunk_ends],
            [(0.0, False), (1.0, False), (2.0, True)],
        )
        self.assertEqual(chunk_ends[-1].generation_tokens, 6)
        self.assertEqual(sum(result.text.count("10") for result in results), 6)


class TestPerChunkLanguage(unittest.TestCase):
    """Auto-detected language must not be reused as the request for later chunks.

    A chunk without speech is answered ``language None<asr_text>``. If that
    detection replaced the request's ``language``, every later chunk would be
    prompted with a forced ``language None`` prefix.
    """

    def test_sequential_chunks_are_each_auto_detected(self):
        model = _make_minimal_model()
        model._generate_single_chunk = Mock(
            side_effect=[
                ("language None<asr_text>", 5, 1),
                ("language English<asr_text>hello", 5, 1),
            ]
        )

        out = model.generate(
            np.zeros(32000),
            chunk_duration=1,
            min_chunk_duration=1,
            language=None,
        )

        calls = model._generate_single_chunk.call_args_list
        self.assertEqual([call.kwargs["language"] for call in calls], [None, None])
        self.assertEqual(
            [segment["language"] for segment in out.segments], [None, "English"]
        )
        self.assertEqual(out.text, "hello")

    def test_explicit_language_is_kept_for_every_chunk(self):
        model = _make_minimal_model()
        model._generate_single_chunk = Mock(
            side_effect=[("first", 5, 1), ("second", 5, 1)]
        )

        out = model.generate(
            np.zeros(32000),
            chunk_duration=1,
            min_chunk_duration=1,
            language="French",
        )

        calls = model._generate_single_chunk.call_args_list
        self.assertEqual(
            [call.kwargs["language"] for call in calls], ["French", "French"]
        )
        self.assertEqual(
            [segment["language"] for segment in out.segments], ["French", "French"]
        )

    def test_batched_chunks_are_each_auto_detected(self):
        model = _make_minimal_model()
        model._generate_chunks_batched = Mock(
            return_value=(
                ["language None<asr_text>", "language English<asr_text>hello"],
                [1, 1],
                [5, 5],
                [True, True],
            )
        )

        out = model.generate(
            np.zeros(32000),
            batch_size=2,
            chunk_duration=1,
            min_chunk_duration=1,
            language=None,
        )

        self.assertIsNone(model._generate_chunks_batched.call_args.kwargs["language"])
        self.assertEqual(
            [segment["language"] for segment in out.segments], [None, "English"]
        )
        self.assertEqual(out.text, "hello")

    def test_streaming_chunks_are_each_auto_detected(self):
        model = _make_minimal_model()
        pieces = {
            1: "language ",
            2: "None",
            3: "<asr_text>",
            4: "English",
            5: "hello",
        }
        model._tokenizer.decode = lambda ids, skip_special_tokens=True: "".join(
            pieces[int(i)] for i in ids
        )
        chunk_tokens = iter([[1, 2, 3], [1, 4, 3, 5]])
        languages = []

        def fake_stream_generate(chunk_audio, **kwargs):
            languages.append(kwargs["language"])
            for token in next(chunk_tokens):
                yield mx.array(token), None

        model.stream_generate = fake_stream_generate

        results = list(
            model.stream_transcribe(
                np.zeros(32000),
                chunk_duration=1,
                min_chunk_duration=1,
                language=None,
            )
        )

        self.assertEqual(languages, [None, None])
        self.assertEqual(
            [(result.text, result.language) for result in results],
            [("", None), ("hello", "English"), ("", "English")],
        )

    def _stream_pieces(self, pieces):
        model = _make_minimal_model()
        model._tokenizer.decode = lambda ids: "".join(pieces[i] for i in ids)
        model.stream_generate = Mock(
            return_value=iter((i, None) for i in range(len(pieces)))
        )
        return list(model.stream_transcribe(np.zeros(16000)))

    def test_streaming_language_header_ends_at_marker(self):
        for pieces, language in [
            (["language", " Canton", "ese", "<asr_text>"], "Cantonese"),
            (["language", " Maced", "onian", "<asr_text>"], "Macedonian"),
            (["language English", "<asr_text>"], "English"),
            (["language", " Klingon", "<asr_text>"], "Klingon"),
            ([], None),
        ]:
            with self.subTest(language=language):
                results = self._stream_pieces(pieces + ["hello", " world"])

                self.assertEqual([r.text for r in results], ["hello", " world", ""])
                self.assertEqual([r.language for r in results], [language] * 3)
                self.assertEqual(results[-1].generation_tokens, 2)

    def test_streaming_cut_off_in_language_header(self):
        for pieces in [
            ["language"],
            ["language", " Canton"],
            ["language", " Canton", "ese"],
            ["language", " None"],
            ["language", " English", "<asr_"],
        ]:
            with self.subTest(pieces=pieces):
                results = self._stream_pieces(pieces)
                self.assertEqual([r.text for r in results], [""])
                self.assertTrue(results[0].is_final)
                self.assertEqual(results[0].generation_tokens, 0)

    def test_streaming_untagged_text_resembling_language_header(self):
        for pieces in [
            ["lang"],
            ["language", " model"],
            ["language", " translation", "."],
            ["language", " English", "."],
        ]:
            with self.subTest(pieces=pieces):
                results = self._stream_pieces(pieces)
                self.assertEqual("".join(r.text for r in results), "".join(pieces))
                self.assertTrue(all(r.language is None for r in results))
                self.assertEqual(results[-1].generation_tokens, len(pieces))

    def test_streaming_finalized_text_keeps_chunk_language(self):
        for language, tokens, expected_language in (
            (None, [1, 2, 3, 4], "English"),
            ("French", [4], "French"),
        ):
            with self.subTest(language=language):
                model = _make_minimal_model()
                model._tokenizer.clean_up_tokenization_spaces = True
                pieces = {
                    1: "language ",
                    2: "English",
                    3: "<asr_text>",
                    4: "hello ",
                }
                model._tokenizer.decode = lambda ids, skip_special_tokens=True: "".join(
                    pieces[int(i)] for i in ids
                )
                model.stream_generate = Mock(
                    return_value=iter((mx.array(token), None) for token in tokens)
                )

                results = list(
                    model.stream_transcribe(np.zeros(16000), language=language)
                )

                self.assertEqual(
                    [(result.text, result.language) for result in results],
                    [
                        ("hello", expected_language),
                        (" ", expected_language),
                        ("", expected_language),
                    ],
                )


class TestListInputGeneration(unittest.TestCase):
    def make_model(self):
        model = Qwen3ASRModel.__new__(Qwen3ASRModel)
        model._generate_one = Mock(
            side_effect=lambda audio, **kwargs: STTOutput(text=audio)
        )
        return model

    def test_list_input_processes_every_item_in_order(self):
        model = self.make_model()

        outputs = model.generate(
            ["first.wav", "second.wav"],
            language=["English", "French"],
            max_tokens=17,
            custom_option=True,
        )

        self.assertEqual(
            [output.text for output in outputs], ["first.wav", "second.wav"]
        )
        self.assertEqual(model._generate_one.call_count, 2)
        first, second = model._generate_one.call_args_list
        self.assertEqual(first.args, ("first.wav",))
        self.assertEqual(first.kwargs["language"], "English")
        self.assertEqual(second.args, ("second.wav",))
        self.assertEqual(second.kwargs["language"], "French")
        self.assertEqual(first.kwargs["max_tokens"], 17)
        self.assertTrue(first.kwargs["custom_option"])
        self.assertEqual(second.kwargs["max_tokens"], 17)

    def test_scalar_language_is_broadcast(self):
        model = self.make_model()

        model.generate(["first.wav", "second.wav"], language="English")

        self.assertEqual(
            [call.kwargs["language"] for call in model._generate_one.call_args_list],
            ["English", "English"],
        )

    def test_single_input_still_returns_one_output(self):
        model = self.make_model()

        output = model.generate("single.wav", language=["English"])

        self.assertIsInstance(output, STTOutput)
        self.assertEqual(output.text, "single.wav")
        model._generate_one.assert_called_once()

    def test_singleton_language_list_is_broadcast(self):
        model = self.make_model()

        model.generate(["first.wav", "second.wav"], language=["English"])

        self.assertEqual(
            [call.kwargs["language"] for call in model._generate_one.call_args_list],
            ["English", "English"],
        )

    def test_language_count_must_match_audio_count(self):
        model = self.make_model()

        with self.assertRaisesRegex(ValueError, "same number"):
            model.generate(
                ["first.wav", "second.wav"],
                language=["English", "French", "German"],
            )

    def test_numpy_list_uses_scalar_generation_path(self):
        model = _make_minimal_model()
        model._generate_single_chunk = Mock(
            side_effect=[("first", 5, 1), ("second", 5, 1)]
        )
        first_audio = np.ones(16000, dtype=np.float32)
        second_audio = np.full(16000, 2, dtype=np.float32)

        outputs = model.generate(
            [first_audio, second_audio],
            language=["English"],
        )

        self.assertEqual([output.text for output in outputs], ["first", "second"])
        calls = model._generate_single_chunk.call_args_list
        np.testing.assert_array_equal(calls[0].args[0], first_audio)
        np.testing.assert_array_equal(calls[1].args[0], second_audio)
        self.assertEqual(
            [call.kwargs["language"] for call in calls],
            ["English", "English"],
        )

    def test_list_input_rejects_streaming(self):
        model = self.make_model()

        with self.assertRaisesRegex(ValueError, "Streaming"):
            model.generate(["first.wav", "second.wav"], stream=True)

        model._generate_one.assert_not_called()

    def test_preprocessing_rejects_list_input(self):
        model = self.make_model()

        with self.assertRaisesRegex(ValueError, "one input"):
            model._preprocess_audio(["first.wav", "second.wav"])

    def test_empty_list_returns_empty_list(self):
        model = self.make_model()

        self.assertEqual(model.generate([]), [])
        model._generate_one.assert_not_called()


if __name__ == "__main__":
    unittest.main()
