import json
from dataclasses import dataclass
from unittest.mock import patch

import pytest

from mlx_audio.stt.eval.runner import _batched, run_seed_tts_eval, run_stt_wer_eval
from mlx_audio.stt.eval.schema import STTEvalSample
from mlx_audio.stt.eval.seed_tts import SeedTTSSample
from mlx_audio.stt.eval.standard import iter_standard_eval_samples


@dataclass
class FakeOutput:
    text: str


class FakeModel:
    def __init__(self):
        self.calls = []

    def generate(self, audio_path, language=None, temperature=None):
        self.calls.append(
            {"audio_path": audio_path, "language": language, "temperature": temperature}
        )
        return FakeOutput(text="hello world")


def test_run_seed_tts_eval_with_fake_model(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not a real wav")
    sample = SeedTTSSample(
        utt_id="utt",
        audio_path=audio_path,
        reference_text="Hello, world!",
        source_path="en/wavs/utt.wav",
    )
    fake_model = FakeModel()

    with patch(
        "mlx_audio.stt.eval.runner.iter_seed_tts_english_samples",
        return_value=iter([sample]),
    ):
        summary = run_seed_tts_eval(
            model=fake_model,
            output_dir=tmp_path / "out",
            language="en",
            gen_kwargs={"temperature": 0.0, "unused": "ignored"},
        )

    assert summary["num_samples"] == 1
    assert summary["language"] == "en"
    assert summary["metrics"] == ["wer"]
    assert "cer_micro" not in summary
    assert not (tmp_path / "out" / "cer.jsonl").exists()
    assert summary["wer_micro"] == 0.0
    assert fake_model.calls == [
        {
            "audio_path": str(audio_path),
            "language": "en",
            "temperature": 0.0,
        }
    ]
    predictions = (tmp_path / "out" / "predictions.jsonl").read_text()
    assert '"hypothesis": "hello world"' in predictions


def test_run_stt_wer_eval_forwards_decode_options(tmp_path):
    class Model:
        def generate(self, audio, **kwargs):
            calls.append(kwargs)
            return FakeOutput(text="hello")

    calls = []
    sample = STTEvalSample("utt", tmp_path / "sample.wav", "hello")
    run_stt_wer_eval(
        model=Model(),
        samples=[sample],
        output_dir=tmp_path,
        dataset_name="custom",
        gen_kwargs={"sample_len": 3, "suppress_blank": False, "temperature": 0},
    )

    assert calls == [{"sample_len": 3, "suppress_blank": False, "temperature": 0}]


@pytest.mark.parametrize("language", ["de", None])
def test_run_stt_wer_eval_prefers_explicit_generation_options(tmp_path, language):
    class Model:
        def generate(self, audio, language=None, verbose=True):
            calls.append((language, verbose))
            return FakeOutput(text="hello")

    calls = []
    summary = run_stt_wer_eval(
        model=Model(),
        samples=[STTEvalSample("utt", tmp_path / "sample.wav", "hello")],
        output_dir=tmp_path,
        dataset_name="custom",
        language="en",
        verbose=True,
        gen_kwargs={"language": language, "verbose": False},
    )

    assert calls == [(language, False)]
    assert summary["language"] == language
    assert json.loads((tmp_path / "summary.json").read_text())["language"] == language


@pytest.mark.parametrize(
    "options",
    [
        {"source_lang": "en", "target_lang": "de"},
        {"source_lang": "de"},
        {"target_lang": "de"},
    ],
)
def test_run_stt_wer_eval_preserves_translation_languages(tmp_path, options):
    class Canary:
        def generate(self, audio, *, source_lang="en", target_lang="en", **kwargs):
            # Canary's language shortcut overrides both sides of the translation.
            assert "language" not in kwargs
            assert source_lang == options.get("source_lang", "en")
            assert target_lang == options.get("target_lang", "en")
            return FakeOutput(text="hello")

    summary = run_stt_wer_eval(
        model=Canary(),
        samples=[STTEvalSample("utt", tmp_path / "sample.wav", "hello")],
        output_dir=tmp_path,
        dataset_name="custom",
        language="en",
        gen_kwargs=options,
    )

    assert summary["language"] is None
    assert summary["generation_kwargs"] == options


def test_run_stt_wer_eval_accepts_bring_your_own_samples(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not a real wav")
    sample = STTEvalSample(
        utt_id="utt",
        audio_path=audio_path,
        reference_text="Hello, world!",
        source_path="custom/sample.wav",
        metadata={"speaker": "abc"},
    )

    summary = run_stt_wer_eval(
        model=FakeModel(),
        samples=[sample],
        output_dir=tmp_path / "out",
        dataset_name="custom",
        dataset_split="test",
    )

    assert summary["dataset_name"] == "custom"
    assert summary["dataset_split"] == "test"
    assert summary["wer_micro"] == 0.0
    prediction = (tmp_path / "out" / "predictions.jsonl").read_text()
    assert '"metadata": {"speaker": "abc"}' in prediction


def test_run_stt_wer_eval_preserves_samples_after_limit(tmp_path):
    samples = iter_standard_eval_samples(
        {"id": uid, "path": tmp_path / f"{uid}.wav", "text": "hello world"}
        for uid in ("A", "B", "C")
    )

    run_stt_wer_eval(FakeModel(), samples, tmp_path, dataset_name="custom", limit=1)

    predictions = (tmp_path / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(line)["utt_id"] for line in predictions] == ["A"]
    assert [sample.utt_id for sample in samples] == ["B", "C"]


def test_resume_with_shared_utterance_id(tmp_path):
    samples = list(
        iter_standard_eval_samples(
            [
                {"id": 1699, "path": "first.wav", "text": "hello world"},
                {"id": 1699, "path": "second.wav", "text": "hello"},
            ]
        )
    )
    model = FakeModel()
    run_stt_wer_eval(model, samples, tmp_path, dataset_name="custom", limit=1)

    for expected_skips in (1, 2):
        summary = run_stt_wer_eval(
            model, samples, tmp_path, dataset_name="custom", skip_existing=True
        )
        assert summary["num_skipped"] == expected_skips
        assert summary["total_edits"] == 1

    predictions = (tmp_path / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(line)["audio_path"] for line in predictions] == [
        "first.wav",
        "second.wav",
    ]


def test_resume_after_audio_cache_dir_changes(tmp_path):
    model = FakeModel()
    for cache_dir in ("first", "second"):
        sample = SeedTTSSample(
            utt_id="utt",
            audio_path=tmp_path / cache_dir / "utt.wav",
            reference_text="hello world",
            source_path="en/wavs/utt.wav",
        )
        summary = run_stt_wer_eval(
            model, [sample], tmp_path, dataset_name="seed-tts", skip_existing=True
        )

    assert summary["num_skipped"] == 1
    assert len(model.calls) == 1
    assert len((tmp_path / "predictions.jsonl").read_text().splitlines()) == 1


def test_run_stt_wer_eval_accepts_explicit_metrics(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not a real wav")
    sample = STTEvalSample(
        utt_id="utt",
        audio_path=audio_path,
        reference_text="Hello, world!",
    )

    summary = run_stt_wer_eval(
        model=FakeModel(),
        samples=[sample],
        output_dir=tmp_path / "out",
        dataset_name="custom",
        metrics=["WER", "wer"],
    )

    assert summary["metrics"] == ["wer"]


def test_character_scores_include_cached_predictions(tmp_path):
    class Model:
        def generate(self, audio):
            return {"a": "你好世介", "b": "ab", "c": ""}[audio]

    samples = list(
        iter_standard_eval_samples(
            [
                {"id": 1, "path": "a", "text": "你好世界！"},
                {"id": 1, "path": "b", "text": "A   b"},
                {"id": 2, "path": "c", "text": "ok"},
            ]
        )
    )
    model = Model()
    run_stt_wer_eval(model, samples, tmp_path, dataset_name="mixed")
    cache = tmp_path / "predictions.jsonl"
    original = cache.read_bytes()
    summary = run_stt_wer_eval(
        model,
        samples,
        tmp_path,
        dataset_name="mixed",
        skip_existing=True,
        metrics=["CER", "wer", "cer"],
    )
    assert summary["metrics"] == ["wer", "cer"]
    assert summary["num_skipped"] == 3
    assert cache.read_bytes() == original
    assert summary["cer_micro"] == pytest.approx(4 / 9)
    assert summary["cer_macro"] == pytest.approx((1 / 4 + 1 / 3 + 1) / 3)
    lines = (tmp_path / "cer.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["source_path"] for r in rows] == ["a", "b", "c"]
    assert [r["cer"] for r in rows] == [1 / 4, 1 / 3, 1.0]
    assert "CER micro: 44.444%" in (tmp_path / "summary.txt").read_text()


def test_character_insertions_on_empty_references(tmp_path):
    model = FakeModel()
    samples = [
        STTEvalSample("a", tmp_path / "a.wav", ""),
        STTEvalSample("b", tmp_path / "b.wav", "..."),
    ]
    run_stt_wer_eval(model, samples[:1], tmp_path, dataset_name="silence")
    summary = run_stt_wer_eval(
        model,
        samples,
        tmp_path,
        dataset_name="silence",
        skip_existing=True,
        metrics=["cer"],
    )
    assert summary["num_skipped"] == 1
    assert len(model.calls) == 2
    assert summary["cer_micro"] == 2 * len("hello world")
    assert summary["cer_macro"] == len("hello world")
    rows = [
        json.loads(line) for line in (tmp_path / "cer.jsonl").read_text().splitlines()
    ]
    assert [row["insertions"] for row in rows] == [11, 11]
    assert rows[0]["source_path"] == str(samples[0].audio_path)


def test_cli_adds_character_error_rate_to_wer(tmp_path, capsys):
    from mlx_audio.stt.eval.cli import main

    sample = STTEvalSample("utt", tmp_path / "sample.wav", "Hello, world!")
    with (
        patch("mlx_audio.stt.eval.runner.load_model", return_value=FakeModel()),
        patch(
            "mlx_audio.stt.eval.runner.iter_seed_tts_english_samples",
            return_value=[sample],
        ),
    ):
        main(["--output-dir", str(tmp_path), "--metrics", "CER"])

    summary = json.loads(capsys.readouterr().out)
    assert summary["metrics"] == ["wer", "cer"]
    assert summary["cer_micro"] == summary["wer_micro"] == 0.0


def test_run_stt_wer_eval_rejects_unsupported_metrics(tmp_path):
    try:
        run_stt_wer_eval(
            model=FakeModel(),
            samples=[],
            output_dir=tmp_path / "out",
            dataset_name="custom",
            metrics=["bleu"],
        )
    except ValueError as exc:
        assert "Unsupported metric" in str(exc)
    else:
        raise AssertionError("Expected unsupported metric failure")


def test_run_seed_tts_eval_dataset_batch_size_processes_all_samples(tmp_path):
    samples = []
    for idx in range(3):
        audio_path = tmp_path / f"sample-{idx}.wav"
        audio_path.write_bytes(b"not a real wav")
        samples.append(
            SeedTTSSample(
                utt_id=f"utt-{idx}",
                audio_path=audio_path,
                reference_text="Hello, world!",
                source_path=f"en/wavs/utt-{idx}.wav",
            )
        )
    fake_model = FakeModel()

    with patch(
        "mlx_audio.stt.eval.runner.iter_seed_tts_english_samples",
        return_value=iter(samples),
    ):
        summary = run_seed_tts_eval(
            model=fake_model,
            output_dir=tmp_path / "out",
            dataset_batch_size=2,
        )

    assert summary["num_samples"] == 3
    assert summary["dataset_batch_size"] == 2
    assert len(fake_model.calls) == 3
    predictions = (tmp_path / "out" / "predictions.jsonl").read_text().splitlines()
    assert len(predictions) == 3


def test_batched_yields_final_partial_batch():
    assert list(_batched([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_run_seed_tts_eval_rejects_invalid_dataset_batch_size(tmp_path):
    try:
        run_seed_tts_eval(
            model=FakeModel(),
            output_dir=tmp_path / "out",
            dataset_batch_size=0,
        )
    except ValueError as exc:
        assert "dataset_batch_size" in str(exc)
    else:
        raise AssertionError("Expected invalid dataset_batch_size failure")


def test_run_seed_tts_eval_rejects_empty_hypotheses(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not a real wav")
    sample = SeedTTSSample(
        utt_id="utt",
        audio_path=audio_path,
        reference_text="Hello",
        source_path="en/wavs/utt.wav",
    )

    class EmptyModel:
        def generate(self, audio_path):
            return FakeOutput(text="")

    with patch(
        "mlx_audio.stt.eval.runner.iter_seed_tts_english_samples",
        return_value=iter([sample]),
    ):
        try:
            run_seed_tts_eval(model=EmptyModel(), output_dir=tmp_path / "out")
        except RuntimeError as exc:
            assert "hypotheses were empty" in str(exc)
        else:
            raise AssertionError("Expected empty hypothesis failure")
