from __future__ import annotations

import inspect
import itertools
import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Optional, TypeVar, Union

import mlx.nn as nn
from tqdm import tqdm

from mlx_audio import audio_io
from mlx_audio.stt.utils import _filter_generate_kwargs, load_model

from .normalize import normalize_for_wer
from .schema import STTEvalSample
from .seed_tts import (
    DEFAULT_DATASET_REPO,
    DEFAULT_REVISION,
    iter_seed_tts_english_samples,
)
from .wer import WERResult, aggregate_wer, compute_wer

T = TypeVar("T")
SUPPORTED_METRICS = ("wer", "cer")
_PredictionIndex = dict[tuple[str, str], tuple[int, dict[str, Any]]]


def run_stt_wer_eval(
    model: Union[str, nn.Module],
    samples: Iterable[STTEvalSample],
    output_dir: str | Path,
    *,
    dataset_name: str,
    dataset_revision: Optional[str] = None,
    dataset_split: Optional[str] = None,
    expected_count: Optional[int] = None,
    summary_metadata: Optional[dict[str, Any]] = None,
    limit: Optional[int] = None,
    language: Optional[str] = None,
    gen_kwargs: Optional[dict[str, Any]] = None,
    skip_existing: bool = False,
    dataset_batch_size: int = 1,
    metrics: Optional[Iterable[str]] = None,
    verbose: bool = False,
) -> dict[str, Any]:
    if dataset_batch_size < 1:
        raise ValueError("dataset_batch_size must be at least 1.")
    metrics = _validate_metrics(metrics)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    predictions_path = output_path / "predictions.jsonl"

    model_id = model if isinstance(model, str) else model.__class__.__name__
    model_obj = load_model(model) if isinstance(model, str) else model
    generate_kwargs = gen_kwargs or {}
    call_kwargs = _resolve_generate_kwargs(
        model_obj, language, generate_kwargs, verbose
    )
    existing: _PredictionIndex = {}
    needs_newline = False
    if skip_existing and predictions_path.exists():
        existing, needs_newline = _load_existing_predictions(predictions_path)

    recovered: dict[int, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    wer_results: list[WERResult] = []
    skipped = 0
    total_wall_time = 0.0

    if not skip_existing:
        predictions_file = open(predictions_path, "w", encoding="utf-8")
    else:
        predictions_file = open(predictions_path, "a", encoding="utf-8")

    try:
        sample_iterable = itertools.islice(samples, limit)
        total = expected_count
        if total is None:
            total = limit
        elif limit is not None:
            total = min(total, limit)
        progress = tqdm(sample_iterable, total=total, desc="STT WER", unit="utt")
        for batch in _batched(progress, dataset_batch_size):
            for sample in batch:
                key = (sample.utt_id, sample.source_path or str(sample.audio_path))
                if key in existing:
                    line_number, cached = existing[key]
                    record = {**cached, "reference": sample.reference_text}
                    wer_results.append(_score_prediction(record))
                    if not record.get("audio_duration_sec"):
                        # The same source may now live in a different cache.
                        duration = _audio_duration_seconds(sample.audio_path)
                        if duration is not None:
                            record["audio_duration_sec"] = duration
                    if record != cached:
                        recovered[line_number] = record
                    records.append(record)
                    total_wall_time += float(record.get("wall_time_sec", 0.0) or 0.0)
                    skipped += 1
                    continue

                started = time.perf_counter()
                try:
                    hypothesis = _extract_text(
                        model_obj.generate(str(sample.audio_path), **call_kwargs)
                    )
                except Exception:
                    predictions_file.flush()
                    raise
                wall_time = time.perf_counter() - started
                total_wall_time += wall_time

                record = {
                    "utt_id": sample.utt_id,
                    "audio_path": str(sample.audio_path),
                    "source_path": sample.source_path,
                    "reference": sample.reference_text,
                    "hypothesis": hypothesis,
                }
                wer_results.append(_score_prediction(record))
                record.update(
                    wall_time_sec=wall_time,
                    audio_duration_sec=_audio_duration_seconds(sample.audio_path),
                    metadata=dict(sample.metadata),
                )
                records.append(record)
                if needs_newline:
                    predictions_file.write("\n")
                    needs_newline = False
                predictions_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            predictions_file.flush()
    finally:
        predictions_file.close()

    if not records:
        raise RuntimeError("No Seed-TTS samples were evaluated.")

    # When no reference has words, as with silence, empty output is correct.
    if any(record.get("reference_normalized", "") for record in records) and all(
        not record.get("hypothesis_normalized", "") for record in records
    ):
        raise RuntimeError("All model hypotheses were empty.")

    aggregates = aggregate_wer(wer_results)
    durations = [float(record.get("audio_duration_sec") or 0) for record in records]
    audio_duration_total = sum(durations)
    # Wall time covers every utterance, including resumed predictions.
    rtf = total_wall_time / audio_duration_total if min(durations) > 0 else None
    summary = {
        "model": str(model_id),
        "dataset_name": dataset_name,
        "dataset_revision": dataset_revision,
        "dataset_split": dataset_split,
        "num_samples": len(records),
        "num_skipped": skipped,
        "dataset_batch_size": dataset_batch_size,
        "metrics": metrics,
        "generation_kwargs": generate_kwargs,
        "language": call_kwargs.get("language"),
        **aggregates,
        "total_wall_time_sec": total_wall_time,
        "total_audio_duration_sec": audio_duration_total,
        "rtf": rtf,
    }
    cer_path = output_path / "cer.jsonl"
    if "cer" in metrics:
        summary.update(_write_character_scores(cer_path, records))
    else:
        cer_path.unlink(missing_ok=True)
    if summary_metadata:
        summary.update(summary_metadata)

    if recovered:
        _update_predictions(predictions_path, recovered)
    _write_summary(output_path, summary)
    return summary


def run_seed_tts_eval(
    model: Union[str, nn.Module],
    output_dir: str | Path,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    revision: str = DEFAULT_REVISION,
    limit: Optional[int] = None,
    language: Optional[str] = None,
    gen_kwargs: Optional[dict[str, Any]] = None,
    skip_existing: bool = False,
    fail_on_missing_audio: bool = True,
    audio_cache_dir: Optional[str | Path] = None,
    dataset_batch_size: int = 1,
    metrics: Optional[Iterable[str]] = None,
    verbose: bool = False,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    audio_cache_path = (
        Path(audio_cache_dir) if audio_cache_dir else output_path / "audio-cache"
    )
    samples = iter_seed_tts_english_samples(
        dataset_repo=dataset_repo,
        revision=revision,
        audio_cache_dir=audio_cache_path,
        limit=limit,
        fail_on_missing_audio=fail_on_missing_audio,
    )
    return run_stt_wer_eval(
        model=model,
        samples=samples,
        output_dir=output_path,
        dataset_name="seed-tts",
        dataset_revision=revision,
        dataset_split="en/standard",
        expected_count=limit,
        summary_metadata={
            "dataset_repo": dataset_repo,
            "locale": "en",
            "set": "standard",
        },
        language=language,
        gen_kwargs=gen_kwargs,
        skip_existing=skip_existing,
        dataset_batch_size=dataset_batch_size,
        metrics=metrics,
        verbose=verbose,
    )


def _validate_metrics(metrics: Optional[Iterable[str]]) -> list[str]:
    normalized = [metric.lower() for metric in (metrics or ["wer"])]
    if not normalized:
        raise ValueError("At least one metric must be requested.")

    unsupported = sorted(set(normalized) - set(SUPPORTED_METRICS))
    if unsupported:
        supported = ", ".join(SUPPORTED_METRICS)
        requested = ", ".join(unsupported)
        raise ValueError(f"Unsupported metric(s): {requested}. Supported: {supported}.")

    return list(dict.fromkeys(["wer", *normalized]))


def _batched(iterable: Iterable[T], batch_size: int) -> Iterator[list[T]]:
    iterator = iter(iterable)
    while batch := list(itertools.islice(iterator, batch_size)):
        yield batch


def _resolve_generate_kwargs(
    model_obj: nn.Module,
    language: Optional[str],
    gen_kwargs: dict[str, Any],
    verbose: bool,
) -> dict[str, Any]:
    parameters = inspect.signature(model_obj.generate).parameters
    call_kwargs = dict(gen_kwargs)
    # Canary reads language from **kwargs and uses it to override both languages.
    if "language" not in parameters and (
        gen_kwargs.get("source_lang") is not None
        or gen_kwargs.get("target_lang") is not None
    ):
        language = None
    if language is not None:
        call_kwargs.setdefault("language", language)
    return _filter_generate_kwargs(parameters, call_kwargs, verbose)


def _extract_text(result: Any) -> str:
    if hasattr(result, "text"):
        return str(result.text).strip()
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict) and "text" in result:
        return str(result["text"]).strip()
    if inspect.isgenerator(result) or hasattr(result, "__iter__"):
        parts: list[str] = []
        for item in result:
            if hasattr(item, "text"):
                parts.append(str(item.text))
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts).strip()
    return str(result).strip()


def _load_existing_predictions(
    predictions_path: Path,
) -> tuple[_PredictionIndex, bool]:
    """Index cached rows and check whether the first append needs a separator."""
    records: _PredictionIndex = {}
    line = b""
    with predictions_path.open("rb") as predictions_file:
        for line_number, line in enumerate(predictions_file):
            if not line.strip():
                continue
            record = json.loads(line)
            utt_id = record.get("utt_id")
            source = record.get("source_path") or record.get("audio_path")
            if utt_id and source:
                records[(str(utt_id), source)] = (line_number, record)
    return records, bool(line) and not line.endswith(b"\n")


def _update_predictions(path: Path, recovered: dict[int, dict[str, Any]]) -> None:
    """Atomically patch only recovered rows, including on a partial resume."""
    with TemporaryDirectory(dir=path.parent) as directory:
        updated = Path(directory) / path.name
        with path.open("rb") as source, updated.open("wb") as target:
            for line_number, line in enumerate(source):
                if line_number in recovered:
                    record = recovered[line_number]
                    line = json.dumps(record, ensure_ascii=False).encode() + b"\n"
                target.write(line)
        shutil.copymode(path, updated)
        updated.replace(path)


def _score_prediction(record: dict[str, Any]) -> WERResult:
    """Reuse a cached score only while both normalized texts still match."""
    reference = normalize_for_wer(record["reference"])
    hypothesis = normalize_for_wer(record["hypothesis"])
    if reference != record.get("reference_normalized") or hypothesis != record.get(
        "hypothesis_normalized"
    ):
        result = compute_wer(reference, hypothesis)
        record.update(
            reference_normalized=reference,
            hypothesis_normalized=hypothesis,
            **result.to_dict(),
        )
        return result

    return WERResult(
        substitutions=int(record["substitutions"]),
        deletions=int(record["deletions"]),
        insertions=int(record["insertions"]),
        reference_tokens=int(record["reference_tokens"]),
        hypothesis_tokens=int(record["hypothesis_tokens"]),
        wer=float(record["wer"]),
    )


def _audio_duration_seconds(path: Path) -> Optional[float]:
    try:
        return audio_io.info(path).duration or None
    except (OSError, RuntimeError, ValueError):
        return None


def _write_character_scores(
    report_path: Path, records: list[dict[str, Any]]
) -> dict[str, float]:
    # A separate report also covers predictions cached before CER was requested.
    total_edits = total_chars = 0
    sum_rates = 0.0
    with report_path.open("w", encoding="utf-8") as report:
        for record in records:
            reference = record["reference_normalized"]
            hypothesis = record["hypothesis_normalized"]
            # Pass characters to the existing scorer to avoid splitting on spaces.
            score = compute_wer(iter(reference), iter(hypothesis))
            rate = score.edits / max(len(reference), 1)
            total_edits += score.edits
            total_chars += len(reference)
            sum_rates += rate
            row = {
                "utt_id": record["utt_id"],
                "source_path": record.get("source_path") or record["audio_path"],
                "reference_characters": len(reference),
                "substitutions": score.substitutions,
                "deletions": score.deletions,
                "insertions": score.insertions,
                "cer": rate,
            }
            report.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "cer_micro": total_edits / max(total_chars, 1),
        "cer_macro": sum_rates / len(records),
    }


def _write_summary(output_path: Path, summary: dict[str, Any]) -> None:
    with open(output_path / "summary.json", "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)
        summary_file.write("\n")

    with open(output_path / "summary.txt", "w", encoding="utf-8") as summary_file:
        summary_file.write(f"Model: {summary['model']}\n")
        dataset_label = summary["dataset_name"]
        if summary.get("dataset_repo"):
            dataset_label = summary["dataset_repo"]
        if summary.get("dataset_revision"):
            dataset_label = f"{dataset_label}@{summary['dataset_revision']}"
        summary_file.write(f"Dataset: {dataset_label}\n")
        summary_file.write(f"Samples: {summary['num_samples']}\n")
        summary_file.write(f"WER micro: {summary['wer_micro'] * 100:.3f}%\n")
        summary_file.write(f"WER macro: {summary['wer_macro'] * 100:.3f}%\n")
        summary_file.write(
            "Sub/Del/Ins: "
            f"{summary['substitution_rate'] * 100:.3f}% / "
            f"{summary['deletion_rate'] * 100:.3f}% / "
            f"{summary['insertion_rate'] * 100:.3f}%\n"
        )
        if "cer_micro" in summary:
            summary_file.write(f"CER micro: {summary['cer_micro'] * 100:.3f}%\n")
            summary_file.write(f"CER macro: {summary['cer_macro'] * 100:.3f}%\n")
        if summary["rtf"] is not None:
            summary_file.write(f"RTF: {summary['rtf']:.3f}\n")
