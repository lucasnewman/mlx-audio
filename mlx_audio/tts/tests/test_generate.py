import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import mlx.core as mx
import numpy as np

from mlx_audio.tts.generate import (
    _SENTENCE_END,
    generate_audio,
    iter_sentences,
    main,
    parse_args,
)
from mlx_audio.tts.tests.test_audio_player import _FakeOutputStream


class TestGenerateArgs(unittest.TestCase):
    def test_save_requires_stream(self):
        test_args = [
            "--model",
            "dummy-model",
            "--text",
            "hello",
            "--save",
        ]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            with self.assertRaises(SystemExit) as exc:
                parse_args()

        self.assertEqual(exc.exception.code, 2)

    def test_save_with_stream_is_allowed(self):
        test_args = [
            "--model",
            "dummy-model",
            "--text",
            "hello",
            "--stream",
            "--save",
        ]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertTrue(args.stream)
        self.assertTrue(args.save)

    def test_generation_options_default_to_none(self):
        test_args = [
            "--model",
            "dummy-model",
            "--text",
            "hello",
        ]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        for name in (
            "voice",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "repetition_penalty",
        ):
            with self.subTest(option=name):
                self.assertIsNone(getattr(args, name))

    def test_explicit_generation_options(self):
        test_args = [
            "--model",
            "dummy-model",
            "--text",
            "hello",
            "--voice",
            "Vivian",
            "--temperature",
            "0",
            "--max_tokens",
            "42",
            "--top_p",
            "1",
            "--top_k",
            "0",
            "--repetition_penalty",
            "1",
        ]
        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertEqual(args.voice, "Vivian")
        self.assertEqual(args.temperature, 0.0)
        self.assertEqual(args.max_tokens, 42)
        self.assertEqual(args.top_p, 1.0)
        self.assertEqual(args.top_k, 0)
        self.assertEqual(args.repetition_penalty, 1.0)

    def test_cfg_scale_defaults_to_none_for_model_defaults(self):
        test_args = [
            "--model",
            "dummy-model",
            "--text",
            "hello",
        ]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertIsNone(args.cfg_scale)

    def test_model_specific_controls_are_optional(self):
        test_args = [
            "--model",
            "dummy-model",
            "--text",
            "hello",
            "--gen_duration",
            "3.2",
            "--steps",
            "30",
            "--stg_scale",
            "1.5",
        ]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertEqual(args.gen_duration, 3.2)
        self.assertEqual(args.steps, 30)
        self.assertEqual(args.stg_scale, 1.5)

    def test_repeated_reference_args_are_lists(self):
        test_args = [
            "--model",
            "dummy-model",
            "--text",
            "hello",
            "--ref_audio",
            "s1.wav",
            "--ref_audio",
            "s2.wav",
            "--ref_text",
            "speaker one",
            "--ref_text",
            "speaker two",
        ]

        with patch.object(sys, "argv", ["generate.py"] + test_args):
            args = parse_args()

        self.assertEqual(args.ref_audio, ["s1.wav", "s2.wav"])
        self.assertEqual(args.ref_text, ["speaker one", "speaker two"])


class TestGenerateAudio(unittest.TestCase):
    @staticmethod
    def _result(audio, sample_rate=24000, segment_idx=0):
        return SimpleNamespace(
            audio=mx.array(audio),
            samples=len(audio),
            sample_rate=sample_rate,
            segment_idx=segment_idx,
            audio_duration="00:00:00.100",
            audio_samples={"samples": len(audio), "samples-per-sec": 1000.0},
            token_count=1,
            prompt={"tokens-per-sec": 10.0},
            real_time_factor=1.0,
            processing_time_seconds=0.1,
            peak_memory_usage=0.1,
        )

    @patch("mlx_audio.tts.generate.audio_write")
    def test_verbose_reports_processing_time_per_second_of_audio(self, audio_write):
        model = MagicMock(sample_rate=24000)
        for rate, elapsed, reported, expected in (
            (8000, 0.5, 4.0, "0.25"),
            (16000, 0.5, 0.25, "0.25"),
            (24000, 4.0, 0.5, "2.00"),
        ):
            with self.subTest(rate=rate, elapsed=elapsed):
                result = self._result(np.zeros(2 * rate), sample_rate=rate)
                result.prompt = {"tokens": 5, "tokens-per-sec": 5 / elapsed}
                result.processing_time_seconds = elapsed
                result.real_time_factor = reported
                model.generate.return_value = [result]
                with patch("sys.stdout", new_callable=io.StringIO) as stdout:
                    self.assertTrue(generate_audio(text="hello", model=model))
                factor = (
                    stdout.getvalue().split("Real-time factor:")[-1].splitlines()[0]
                )
                self.assertEqual(factor.strip(), expected)
                self.assertEqual(result.real_time_factor, reported)
        self.assertEqual(audio_write.call_count, 3)

    @patch("mlx_audio.tts.generate.AudioPlayer")
    @patch("mlx_audio.tts.generate.write_joined_audio")
    def test_verbose_stream_saves_chunks_with_partial_stats(self, write, player):
        model = MagicMock(sample_rate=24000)
        first = self._result(np.zeros(2400))
        first.prompt = {"text": "hello", "ref_text": None}  # ArkTTS
        first.audio_samples = {"samples-per-sec": 24000.0}
        second = self._result(np.zeros(4800))
        second.prompt = {"tokens": 4}  # Confucius4
        second.audio_samples = {"samples": 4800}
        second.processing_time_seconds = 0.0
        model.generate.return_value = [first, second, self._result([])]

        with patch("sys.stdout", new_callable=io.StringIO) as stdout:
            self.assertTrue(
                generate_audio(
                    text="hello", model=model, stream=True, save=True, join_audio=True
                )
            )
        write.assert_called_once()
        self.assertEqual(len(write.call_args.args[1]), 2)
        self.assertEqual(player.return_value.queue_audio.call_count, 2)
        self.assertEqual(stdout.getvalue().count("Real-time factor:"), 2)
        self.assertRegex(stdout.getvalue(), r"Prompt:\s+4 tokens")

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.AudioPlayer")
    def test_stream_save_writes_joined_audio(
        self, mock_audio_player, mock_audio_write, _mock_print
    ):
        player = MagicMock()
        mock_audio_player.return_value = player

        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [
            self._result([0.1, 0.2]),
            self._result([0.3, 0.4]),
        ]

        generate_audio(
            text="hello",
            model=model,
            stream=True,
            save=True,
            verbose=False,
        )

        mock_audio_player.assert_called_once_with(sample_rate=24000)
        self.assertEqual(player.queue_audio.call_count, 2)
        player.wait_for_drain.assert_called_once()
        player.stop.assert_called_once()

        mock_audio_write.assert_called_once()
        args, kwargs = mock_audio_write.call_args
        self.assertEqual(args[0], "audio_000.wav")
        np.testing.assert_allclose(np.array(args[1]), np.array([0.1, 0.2, 0.3, 0.4]))
        self.assertEqual(args[2], 24000)
        self.assertEqual(kwargs["format"], "wav")

        self.assertTrue(model.generate.call_args.kwargs["stream"])

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.AudioPlayer")
    def test_stream_save_groups_chunks_by_segment(
        self, mock_audio_player, mock_audio_write, _mock_print
    ):
        player = MagicMock()
        mock_audio_player.return_value = player

        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [
            self._result([0.1, 0.2]),
            self._result([0.3, 0.4]),
            self._result([0.5, 0.6], segment_idx=1),
        ]

        generate_audio(
            text="hello",
            model=model,
            stream=True,
            save=True,
            verbose=False,
        )

        self.assertEqual(mock_audio_write.call_count, 2)

        first_args, first_kwargs = mock_audio_write.call_args_list[0]
        self.assertEqual(first_args[0], "audio_000.wav")
        np.testing.assert_allclose(
            np.array(first_args[1]), np.array([0.1, 0.2, 0.3, 0.4])
        )
        self.assertEqual(first_args[2], 24000)
        self.assertEqual(first_kwargs["format"], "wav")

        second_args, second_kwargs = mock_audio_write.call_args_list[1]
        self.assertEqual(second_args[0], "audio_001.wav")
        np.testing.assert_allclose(np.array(second_args[1]), np.array([0.5, 0.6]))
        self.assertEqual(second_args[2], 24000)
        self.assertEqual(second_kwargs["format"], "wav")

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.AudioPlayer")
    def test_stream_save_skips_an_empty_final_chunk(
        self, mock_audio_player, mock_audio_write, _mock_print
    ):
        mock_audio_player.return_value = MagicMock()
        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [
            self._result([0.1, 0.2]),
            self._result([0.3, 0.4], segment_idx=1),
            self._result([], segment_idx=2),
        ]

        succeeded = generate_audio(
            text="hello",
            model=model,
            stream=True,
            save=True,
            verbose=False,
        )

        self.assertTrue(succeeded)
        self.assertEqual(mock_audio_player.return_value.queue_audio.call_count, 2)
        self.assertEqual(
            [args[0] for args, _ in mock_audio_write.call_args_list],
            ["audio_000.wav", "audio_001.wav"],
        )

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.os.makedirs")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.AudioPlayer")
    def test_stream_save_join_audio_uses_output_path_and_prefix(
        self,
        mock_audio_player,
        mock_audio_write,
        mock_makedirs,
        _mock_print,
    ):
        player = MagicMock()
        mock_audio_player.return_value = player

        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [
            self._result([0.1, 0.2]),
            self._result([0.3, 0.4]),
        ]

        generate_audio(
            text="hello",
            model=model,
            output_path="./out",
            file_prefix="watch",
            stream=True,
            save=True,
            join_audio=True,
            verbose=False,
        )

        mock_makedirs.assert_called_once_with("./out", exist_ok=True)
        mock_audio_write.assert_called_once()
        args, kwargs = mock_audio_write.call_args
        self.assertEqual(args[0], "./out/watch.wav")
        np.testing.assert_allclose(np.array(args[1]), np.array([0.1, 0.2, 0.3, 0.4]))
        self.assertEqual(args[2], 24000)
        self.assertEqual(kwargs["format"], "wav")

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.AudioPlayer")
    def test_stream_without_save_does_not_write(
        self, mock_audio_player, mock_audio_write, _mock_print
    ):
        player = MagicMock()
        mock_audio_player.return_value = player

        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [self._result([0.1, 0.2])]

        generate_audio(
            text="hello",
            model=model,
            stream=True,
            save=False,
            verbose=False,
        )

        mock_audio_write.assert_not_called()
        mock_audio_player.assert_called_once_with(sample_rate=24000)
        player.queue_audio.assert_called_once()
        player.wait_for_drain.assert_called_once()
        player.stop.assert_called_once()

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    def test_generate_audio_omits_none_max_tokens(self, mock_audio_write, _mock_print):
        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [self._result([0.1, 0.2])]

        generate_audio(
            text="hello",
            model=model,
            max_tokens=None,
            gen_duration=None,
            stg_scale=None,
            verbose=False,
        )

        self.assertNotIn("max_tokens", model.generate.call_args.kwargs)
        self.assertNotIn("cfg_scale", model.generate.call_args.kwargs)
        self.assertNotIn("ddpm_steps", model.generate.call_args.kwargs)
        self.assertNotIn("gen_duration", model.generate.call_args.kwargs)
        self.assertNotIn("stg_scale", model.generate.call_args.kwargs)
        mock_audio_write.assert_called_once()

    @patch("builtins.print")
    def test_generate_audio_leaves_generation_defaults_to_model(self, _mock_print):
        received = []

        class Model:
            sample_rate = 24000

            def generate(
                self,
                *,
                voice="model-voice",
                temperature=0.3,
                max_tokens=512,
                top_p=0.95,
                top_k=40,
                repetition_penalty=1.2,
                **kwargs,
            ):
                received.append(
                    (voice, temperature, max_tokens, top_p, top_k, repetition_penalty)
                )
                return iter(())

        generate_audio(text="hello", model=Model(), verbose=False)
        generate_audio(
            text="hello",
            model=Model(),
            verbose=False,
            voice=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            repetition_penalty=None,
        )
        self.assertEqual(
            received,
            [("model-voice", 0.3, 512, 0.95, 40, 1.2)] * 2,
        )

    @patch("builtins.print")
    def test_cli_forwards_only_explicit_generation_options(self, _mock_print):
        model = MagicMock(sample_rate=24000)
        model.generate.return_value = iter(())
        argv = [
            "generate.py",
            "--model",
            "dummy-model",
            "--text",
            "hello",
            "--voice",
            "Vivian",
            "--temperature",
            "0",
            "--max_tokens",
            "42",
            "--top_p",
            "1",
            "--top_k",
            "0",
            "--repetition_penalty",
            "1",
        ]
        with patch.object(sys, "argv", argv):
            options = vars(parse_args())
        options["model"] = model
        generate_audio(**options)

        forwarded = model.generate.call_args.kwargs
        self.assertEqual(forwarded["voice"], "Vivian")
        self.assertEqual(forwarded["temperature"], 0.0)
        self.assertEqual(forwarded["max_tokens"], 42)
        self.assertEqual(forwarded["top_p"], 1.0)
        self.assertEqual(forwarded["top_k"], 0)
        self.assertEqual(forwarded["repetition_penalty"], 1.0)

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.load_audio")
    @patch("mlx_audio.tts.generate.os.path.exists")
    def test_generate_audio_preserves_reference_paths_for_models_that_opt_in(
        self,
        mock_exists,
        mock_load_audio,
        mock_audio_write,
        _mock_print,
    ):
        mock_exists.return_value = True
        model = MagicMock()
        model.sample_rate = 48000
        model.preserve_ref_audio_path = True

        def generate(text, ref_audio=None, ref_text=None, **kwargs):
            pass

        model.generate = create_autospec(
            generate,
            return_value=[self._result([0.1, 0.2], sample_rate=48000)],
        )

        generate_audio(
            text="hello",
            model=model,
            ref_audio="speaker.wav",
            stt_model=None,
            verbose=False,
        )

        mock_exists.assert_called_once_with("speaker.wav")
        mock_load_audio.assert_not_called()
        self.assertEqual(model.generate.call_args.kwargs["ref_audio"], "speaker.wav")
        mock_audio_write.assert_called_once()

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.load_audio")
    @patch("mlx_audio.tts.generate.os.path.exists")
    def test_generate_audio_passes_multiple_references(
        self,
        mock_exists,
        mock_load_audio,
        mock_audio_write,
        _mock_print,
    ):
        mock_exists.return_value = True
        mock_load_audio.side_effect = [
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.3, 0.4], dtype=np.float32),
        ]
        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [self._result([0.1, 0.2])]

        generate_audio(
            text="[S1] hello [S2] hi",
            model=model,
            ref_audio=["s1.wav", "s2.wav"],
            ref_text=["speaker one", "speaker two"],
            verbose=False,
        )

        self.assertEqual(mock_load_audio.call_count, 2)
        call_kwargs = model.generate.call_args.kwargs
        self.assertEqual(len(call_kwargs["ref_audio"]), 2)
        self.assertEqual(call_kwargs["ref_text"], ["speaker one", "speaker two"])
        mock_audio_write.assert_called_once()

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.load_audio")
    @patch("mlx_audio.tts.generate.os.path.exists", return_value=True)
    def _transcribe_reference(
        self,
        model_type,
        sample_rate,
        _mock_exists,
        mock_load_audio,
        _mock_audio_write,
        _mock_print,
    ):
        """Generates with speaker.wav and no ref_text. Returns what the STT
        model received and what load_audio returned."""
        transcript = "Automatically transcribed reference."
        mock_load_audio.return_value = mx.zeros(16)
        model = MagicMock(model_type=model_type, sample_rate=sample_rate)

        def generate(text, ref_audio=None, ref_text=None, **kwargs):
            pass

        model.generate = create_autospec(
            generate,
            return_value=[self._result([0.1, 0.2], sample_rate=sample_rate)],
        )
        stt_model = MagicMock()
        stt_model.generate.return_value = SimpleNamespace(text=transcript)

        generate_audio(
            text="hello",
            model=model,
            ref_audio="speaker.wav",
            stt_model=stt_model,
            verbose=False,
        )

        self.assertEqual(model.generate.call_args.kwargs["ref_text"], transcript)
        stt_model.generate.assert_called_once()
        return stt_model.generate.call_args.args[0], mock_load_audio.return_value

    def test_missing_ref_text_is_transcribed_from_the_reference_file(self):
        # Loaded for a 44.1 kHz model, the audio would reach Whisper as 16 kHz.
        heard, _ = self._transcribe_reference("fish_qwen3_omni", 44100)
        self.assertEqual(heard, "speaker.wav")

    def test_volume_normalized_references_are_transcribed_without_reloading(self):
        heard, loaded = self._transcribe_reference("spark", 16000)
        self.assertIs(heard, loaded)

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    def test_voice_is_omitted_when_none(self, mock_audio_write, _mock_print):
        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [self._result([0.1, 0.2])]

        generate_audio(text="hello", model=model, voice=None, verbose=False)

        self.assertNotIn("voice", model.generate.call_args.kwargs)

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    def test_voice_is_forwarded_when_set(self, mock_audio_write, _mock_print):
        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [self._result([0.1, 0.2])]

        generate_audio(text="hello", model=model, voice="af_heart", verbose=False)

        self.assertEqual(model.generate.call_args.kwargs["voice"], "af_heart")

    def test_iter_sentences_waits_for_sentence_ends_across_chunks(self):
        cases = [
            (
                ["Hello wor", "ld. How", " are you?", " Fine"],
                ["Hello world.", "How are you?", "Fine"],
            ),
            (["It costs 3.", "5 dollars. Ok."], ["It costs 3.5 dollars.", "Ok."]),
            (["Done.", " Next one."], ["Done.", "Next one."]),
            (["Wait.", ".", "!", "”", ")", "", " Next"], ["Wait..!”)", "Next"]),
            (["Really?", "no", " space. ", "Yep"], ["Really?no space.", "Yep"]),
            (["「本当！？」次。"], ["「本当！？」", "次。"]),
            (["「本当！", "？」次。"], ["「本当！？」", "次。"]),
            (["他说：“你好！", "”再见。"], ["他说：“你好！”", "再见。"]),
            (["（「真的？", "", "！", "」", "）"], ["（「真的？！」）"]),
            (['He said "hi." Then', " left."], ['He said "hi."', "Then left."]),
            (["- one\n- tw", "o\n\nEnd"], ["- one", "- two", "End"]),
            (["", "  ", "Hi!"], ["Hi!"]),
            (["Hmm. ... Ok."], ["Hmm.", "Ok."]),
            (
                ["He said “hi.” Then", " left."],
                ["He said “hi.”", "Then left."],
            ),
            (
                ["你好。今天", "很好！是"],
                ["你好。", "今天很好！", "是"],
            ),
            ([], []),
            (["no final punctuation"], ["no final punctuation"]),
        ]
        for chunks, expected in cases:
            with self.subTest(chunks=chunks):
                self.assertEqual(list(iter_sentences(chunks)), expected)

    def test_iter_sentences_yields_cjk_before_reading_the_rest(self):
        def chunks():
            yield "“真的？"
            yield "！”下"
            self.fail("Read past the first character of the next sentence")

        self.assertEqual(next(iter_sentences(chunks())), "“真的？！”")

    def test_iter_sentences_scans_only_new_text(self):
        chunks = ["word "] * 256 + ["3.", "5! ", "Done"]
        with patch(
            "mlx_audio.tts.generate._SENTENCE_END", wraps=_SENTENCE_END
        ) as pattern:
            self.assertEqual(
                list(iter_sentences(chunks)), ["word " * 256 + "3.5!", "Done"]
            )
        scanned = sum(len(call.args[0]) for call in pattern.finditer.call_args_list)
        self.assertEqual(scanned, sum(map(len, chunks)))

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    def test_text_stream_generates_each_sentence_in_order(
        self, mock_audio_write, _mock_print
    ):
        model = MagicMock(sample_rate=24000)
        model.generate.side_effect = lambda **kwargs: iter(
            [self._result([0.1]), self._result([0.2], segment_idx=1)]
            if kwargs["text"].startswith("Second")
            else [self._result([0.1])]
        )

        ok = generate_audio(
            text=iter(["First one. Sec", "ond one. Third"]),
            model=model,
            voice="af_heart",
            verbose=False,
        )

        self.assertTrue(ok)
        calls = model.generate.call_args_list
        self.assertEqual(
            [call.kwargs["text"] for call in calls],
            ["First one.", "Second one.", "Third"],
        )
        self.assertTrue(all(call.kwargs["voice"] == "af_heart" for call in calls))
        self.assertEqual(
            [call.args[0] for call in mock_audio_write.call_args_list],
            ["audio_000.wav", "audio_001.wav", "audio_002.wav", "audio_003.wav"],
        )

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.AudioPlayer")
    def test_text_stream_with_stream_save_writes_one_file_per_sentence(
        self, mock_audio_player, mock_audio_write, _mock_print
    ):
        player = MagicMock()
        mock_audio_player.return_value = player
        model = MagicMock(sample_rate=24000)
        model.generate.side_effect = lambda **kwargs: iter(
            [self._result([0.1, 0.2]), self._result([0.3])]
        )

        generate_audio(
            text=iter(["One. ", "Two."]),
            model=model,
            stream=True,
            save=True,
            verbose=False,
        )

        self.assertEqual(player.queue_audio.call_count, 4)
        self.assertEqual(
            [call.args[0] for call in mock_audio_write.call_args_list],
            ["audio_000.wav", "audio_001.wav"],
        )
        np.testing.assert_allclose(
            np.array(mock_audio_write.call_args_list[1].args[1]),
            np.array([0.1, 0.2, 0.3]),
        )

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    def test_text_stream_join_audio_writes_one_file(
        self, mock_audio_write, _mock_print
    ):
        model = MagicMock(sample_rate=24000)
        model.generate.side_effect = lambda **kwargs: iter([self._result([0.5])])

        generate_audio(
            text=iter(["One. Two."]), model=model, join_audio=True, verbose=False
        )

        mock_audio_write.assert_called_once()
        args, _ = mock_audio_write.call_args
        self.assertEqual(args[0], "audio.wav")
        np.testing.assert_allclose(np.array(args[1]), np.array([0.5, 0.5]))

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.AudioPlayer")
    def test_text_stream_with_stream_save_join_writes_one_file(
        self, mock_audio_player, mock_audio_write, _mock_print
    ):
        mock_audio_player.return_value = MagicMock()
        model = MagicMock(sample_rate=24000)
        model.generate.side_effect = lambda **kwargs: iter(
            [self._result([0.1]), self._result([0.2])]
        )

        generate_audio(
            text=iter(["One. ", "Two."]),
            model=model,
            stream=True,
            save=True,
            join_audio=True,
            verbose=False,
        )

        mock_audio_write.assert_called_once()
        args, _ = mock_audio_write.call_args
        self.assertEqual(args[0], "audio.wav")
        np.testing.assert_allclose(np.array(args[1]), np.array([0.1, 0.2, 0.1, 0.2]))

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.audio_player.sd.OutputStream")
    def test_text_stream_plays_first_sentence_before_stream_ends(
        self, output_stream, _mock_audio_write, _mock_print
    ):
        played = []
        played_before_next_token = []
        output_stream.side_effect = lambda **kw: _FakeOutputStream(played=played, **kw)
        model = MagicMock(sample_rate=24000)
        model.generate.side_effect = lambda **kwargs: iter([self._result([0.25])])

        def llm_tokens():
            yield "Hello! "
            played_before_next_token.extend(played)
            yield "More text."

        self.assertTrue(
            generate_audio(text=llm_tokens(), model=model, play=True, verbose=False)
        )
        self.assertEqual(len(played_before_next_token), 1)
        self.assertEqual(played_before_next_token[0][0], 0.25)
        self.assertEqual(len(played), 2)

    @patch("mlx_audio.tts.audio_player.sd.OutputStream")
    def test_text_stream_disconnect_aborts_and_closes_playback(self, output_stream):
        model = MagicMock(sample_rate=24000)
        model.generate.return_value = [self._result(np.ones(48000))]

        def disconnected():
            yield "Hello! "
            raise ConnectionError("stream disconnected")

        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertFalse(
                generate_audio(
                    text=disconnected(), model=model, stream=True, verbose=False
                )
            )
        self.assertIn("stream disconnected", stderr.getvalue())
        device = output_stream.return_value
        device.start.assert_called_once()
        device.abort.assert_called_once()
        device.close.assert_called_once()

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    def test_empty_text_stream_generates_nothing(self, mock_audio_write, _mock_print):
        model = MagicMock(sample_rate=24000)

        self.assertFalse(
            generate_audio(text=iter(["", "  ", "..."]), model=model, verbose=False)
        )
        model.generate.assert_not_called()
        mock_audio_write.assert_not_called()

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    def test_str_and_list_text_are_passed_through_unchanged(
        self, _mock_audio_write, _mock_print
    ):
        model = MagicMock(sample_rate=24000)
        model.generate.side_effect = lambda **kwargs: iter([self._result([0.1])])

        generate_audio(text="One. Two.", model=model, verbose=False)
        generate_audio(text=["one", "two"], model=model, verbose=False)

        self.assertEqual(
            [call.kwargs["text"] for call in model.generate.call_args_list],
            ["One. Two.", ["one", "two"]],
        )


class TestMain(unittest.TestCase):
    @staticmethod
    def _argv(*extra):
        return [
            "generate.py",
            "--model",
            "fake-model",
            "--text",
            "hello",
            *extra,
        ]

    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.load_model")
    def test_main_exits_nonzero_when_reference_audio_is_missing(
        self, mock_load_model, mock_audio_write
    ):
        model = MagicMock()
        model.sample_rate = 24000
        mock_load_model.return_value = model

        stderr = io.StringIO()
        with (
            patch.object(
                sys, "argv", self._argv("--ref_audio", "/nonexistent/reference.wav")
            ),
            patch.object(sys, "stderr", stderr),
        ):
            with self.assertRaises(SystemExit) as exc:
                main()

        self.assertNotEqual(exc.exception.code, 0)
        self.assertIn("Reference audio file not found", stderr.getvalue())
        model.generate.assert_not_called()
        mock_audio_write.assert_not_called()

    @patch("mlx_audio.tts.generate.AudioPlayer")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.load_model")
    def test_main_exits_nonzero_when_no_audio_is_generated(
        self, mock_load_model, mock_audio_write, mock_audio_player
    ):
        model = MagicMock(sample_rate=24000)
        mock_load_model.return_value = model
        empty_chunk = TestGenerateAudio._result([])
        for flags, chunks in (
            ((), []),
            ((), [empty_chunk]),
            (("--stream", "--save"), [empty_chunk]),
        ):
            model.generate.return_value = iter(chunks)
            stderr = io.StringIO()
            with (
                self.subTest(flags=flags, chunk_count=len(chunks)),
                patch.object(sys, "argv", self._argv(*flags)),
                patch.object(sys, "stderr", stderr),
            ):
                with self.assertRaises(SystemExit) as exc:
                    main()

                self.assertEqual(exc.exception.code, 1)
                self.assertIn("No audio was generated", stderr.getvalue())
                mock_audio_write.assert_not_called()
                mock_audio_player.return_value.queue_audio.assert_not_called()

    @patch("builtins.print")
    @patch("mlx_audio.tts.generate.audio_write")
    @patch("mlx_audio.tts.generate.load_model")
    def test_main_writes_audio_and_returns_on_success(
        self, mock_load_model, mock_audio_write, _mock_print
    ):
        model = MagicMock()
        model.sample_rate = 24000
        model.generate.return_value = [TestGenerateAudio._result([0.1, 0.2])]
        mock_load_model.return_value = model

        with patch.object(sys, "argv", self._argv()):
            main()

        mock_audio_write.assert_called_once()
        args, kwargs = mock_audio_write.call_args
        self.assertEqual(args[0], "audio_000.wav")
        self.assertEqual(kwargs["format"], "wav")
