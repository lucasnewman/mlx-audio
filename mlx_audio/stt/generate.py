import argparse
import contextlib
import html
import inspect
import json
import math
import os
import sys
import time
from pprint import pprint
from typing import List, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from mlx_audio.stt.models.base import STTOutput
from mlx_audio.stt.utils import _filter_generate_kwargs, is_tinyasr_source, load_model


def parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="Generate transcriptions from audio files",
        argument_default=argparse.SUPPRESS,
    )
    parser.set_defaults(
        _cli_defaults={
            "max_tokens": 8192,
            "language": "en",
            "chunk_duration": 30.0,
            "frame_threshold": 25,
            "prefill_step_size": 2048,
            "stream": False,
        }
    )
    parser.add_argument(
        "--model",
        default="mlx-community/whisper-large-v3-turbo",
        type=str,
        help="Path to the model",
    )
    parser.add_argument(
        "--audio", type=str, required=True, help="Path to the audio file"
    )
    parser.add_argument(
        "--output-path", type=str, required=True, help="Path to save the output"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="txt",
        choices=["txt", "srt", "vtt", "json"],
        help="Output format (txt, srt, vtt, or json)",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=False, help="Verbose output"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Maximum number of new tokens to generate",
    )
    parser.add_argument(
        "--max-parallel-segments",
        dest="batch_size",
        type=int,
        default=None,
        metavar="SEGMENTS",
        help=(
            "Maximum number of audio segments to transcribe in parallel for "
            "models that support segment batching"
        ),
    )
    parser.add_argument(
        "--language",
        type=str,
        help="Language code (e.g. en, es, fr, de, etc.)",
    )
    parser.add_argument(
        "--chunk-duration",
        type=float,
        help="Chunk duration in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--frame-threshold",
        type=int,
        help="Frame threshold (default: 25)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the transcription as it is generated (default: False)",
    )
    parser.add_argument(
        "--context",
        type=str,
        default=None,
        help="Context string with hotwords or metadata to guide transcription",
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        help="Prefill step size (default: 2048)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom prompt for the model (e.g. 'Describe the audio content.')",
    )
    parser.add_argument(
        "--gen-kwargs",
        type=json.loads,
        default=None,
        help="Additional generate kwargs as JSON (e.g. '{\"min_chunk_duration\": 1.0}')",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="",
        help="Text to align (for forced alignment models)",
    )
    return parser.parse_args(argv)


def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS,mmm format for SRT/VTT"""
    # Round to whole milliseconds first, then decompose, so a value that
    # rounds up at a minute/hour boundary carries into the next field instead
    # of emitting an illegal seconds field (e.g. 59.9996 -> "00:00:60,000").
    total_ms = int(round(seconds * 1000))
    hours, total_ms = divmod(total_ms, 3_600_000)
    minutes, total_ms = divmod(total_ms, 60_000)
    secs, milliseconds = divmod(total_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS.mmm format for VTT"""
    return format_timestamp(seconds).replace(",", ".")


def _has_display_interval(cue):
    start, end = cue.get("start"), cue.get("end")
    if start is None or end is None or start < 0:
        return False
    start_ms, end_ms = start * 1000, end * 1000
    return (
        math.isfinite(start_ms)
        and math.isfinite(end_ms)
        and round(start_ms) < round(end_ms)
    )


def _get_cues(segments):
    """Extract subtitle cues, rejecting text without timestamps."""
    sentences = getattr(segments, "sentences", None)
    if sentences:
        entries = ({"start": s.start, "end": s.end, "text": s.text} for s in sentences)
    else:
        entries = getattr(segments, "segments", None) or ()

    cues = []
    for s in entries:
        # A stream can end with a timed final marker after the last word.
        if not s["text"].strip():
            continue
        words = s.get("words")
        if words and all(_has_display_interval(w) for w in words):
            # Some alignments omit words. Only replace the segment when the
            # words cover its text, allowing for spaces between tokens.
            word_text = "".join(w["word"] for w in words)
            if "".join(word_text.split()) == "".join(s["text"].split()):
                cues.extend(
                    {"start": w["start"], "end": w["end"], "text": w["word"]}
                    for w in words
                )
                continue
        if not _has_display_interval(s):
            raise ValueError(
                "Subtitle export requires timestamps with a positive duration "
                "at millisecond precision. Use TXT or JSON for untimed transcripts."
            )
        cues.append({"start": s["start"], "end": s["end"], "text": s["text"]})
    if not cues and segments.text.strip():
        raise ValueError(
            "Subtitle export requires timestamps. Use TXT or JSON for untimed transcripts."
        )
    return cues


def save_as_txt(segments, output_path: str):
    with (
        open(f"{output_path}.txt", "w", encoding="utf-8")
        if output_path != "-"
        else contextlib.nullcontext(sys.stdout)
    ) as f:
        f.write(segments.text)


def save_as_srt(segments, output_path: str):
    cues = _get_cues(segments)
    with (
        open(f"{output_path}.srt", "w", encoding="utf-8")
        if output_path != "-"
        else contextlib.nullcontext(sys.stdout)
    ) as f:
        for i, cue in enumerate(cues, 1):
            f.write(f"{i}\n")
            f.write(
                f"{format_timestamp(cue['start'])} --> {format_timestamp(cue['end'])}\n"
            )
            f.write(f"{cue['text']}\n\n")


def save_as_vtt(segments, output_path: str):
    cues = _get_cues(segments)
    with (
        open(f"{output_path}.vtt", "w", encoding="utf-8")
        if output_path != "-"
        else contextlib.nullcontext(sys.stdout)
    ) as f:
        f.write("WEBVTT\n\n")
        for i, cue in enumerate(cues, 1):
            f.write(f"{i}\n")
            f.write(
                f"{format_vtt_timestamp(cue['start'])} --> {format_vtt_timestamp(cue['end'])}\n"
            )
            # WebVTT interprets tags and character references in cue text.
            f.write(f"{html.escape(cue['text'], quote=False)}\n\n")


def save_as_json(segments, output_path: str):
    sentences = getattr(segments, "sentences", None)
    if sentences is not None:
        result = {
            "text": segments.text,
            "sentences": [
                {
                    "text": s.text,
                    "start": s.start,
                    "end": s.end,
                    "duration": s.duration,
                    "tokens": [
                        {
                            "text": t.text,
                            "start": t.start,
                            "end": t.end,
                            "duration": t.duration,
                        }
                        for t in s.tokens
                    ],
                }
                for s in sentences
            ],
        }
        # Add speaker_id only if it exists
        for i, s in enumerate(sentences):
            if hasattr(s, "speaker_id"):
                result["sentences"][i]["speaker_id"] = s.speaker_id
    else:
        result = {
            "text": segments.text,
            "segments": [],
        }
        for s in getattr(segments, "segments", None) or ():
            seg = {"text": s["text"]}
            if "start" in s or "end" in s:
                seg["start"] = s.get("start")
                seg["end"] = s.get("end")
                seg["duration"] = (
                    seg["end"] - seg["start"]
                    if seg["start"] is not None and seg["end"] is not None
                    else None
                )
            # Add word-level timestamps if available
            if "words" in s and s["words"]:
                seg["words"] = s["words"]
            # Add speaker_id if available
            if "speaker_id" in s:
                seg["speaker_id"] = s["speaker_id"]
            if "token_logprobs" in s:
                for key in (
                    "token_ids",
                    "token_logprobs",
                    "avg_logprob",
                    "min_logprob",
                ):
                    if key in s:
                        seg[key] = s[key]
            result["segments"].append(seg)

    for key in ("unaligned_words", "alignment_error"):
        value = getattr(segments, key, None)
        if value is not None:
            result[key] = value

    with (
        open(f"{output_path}.json", "w", encoding="utf-8")
        if output_path != "-"
        else contextlib.nullcontext(sys.stdout)
    ) as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


# A stream on the default device just for generation
generation_stream = mx.new_stream(mx.default_device())


def generate_transcription(
    model: Optional[Union[str, nn.Module]] = None,
    audio: Union[str, mx.array] = None,
    output_path: str = "transcript",
    format: str = "txt",
    verbose: bool = False,
    text: str = "",
    **kwargs,
):
    """Generate transcriptions from audio files.

    Args:
        model: Path to the model or the model instance.
        audio: Path to the audio file (str), or audio waveform (mx.array).
        output_path: Path to save the output.
        format: Output format (txt, srt, vtt, or json).
        verbose: Verbose output.
        text: Text to align (for forced alignment models).
        **kwargs: Additional arguments for the model's generate method.

    Returns:
        segments: The generated transcription segments.
    """
    segments = _transcribe(model, audio, output_path, format, verbose, text, **kwargs)
    _save_transcription(segments, output_path, format)
    return segments


def _transcribe(
    model, audio, output_path, format, verbose, text, _cli_defaults=None, **kwargs
):
    if model is None:
        raise ValueError("Model path or model instance must be provided.")

    gen_kwargs = kwargs.pop("gen_kwargs", None)
    if gen_kwargs:
        kwargs.update(gen_kwargs)

    if isinstance(model, str):
        if is_tinyasr_source(model):
            # Select one pack before downloading. Let a local pack supply its default language.
            kwargs.setdefault("language", None)
            model = load_model(model, language=kwargs["language"])
        else:
            model = load_model(model)

    mx.reset_peak_memory()
    start_time = time.time()
    if verbose:
        print("=" * 10)
        print(f"\033[94mAudio path:\033[0m {audio}")
        print(f"\033[94mOutput path:\033[0m {output_path}")
        print(f"\033[94mFormat:\033[0m {format}")

    # Add text to kwargs if provided (for forced alignment)
    if text:
        kwargs["text"] = text

    parameters = inspect.signature(model.generate).parameters
    for key, value in (_cli_defaults or {}).items():
        if key in parameters:
            kwargs.setdefault(key, value)
    kwargs = _filter_generate_kwargs(parameters, kwargs, verbose)

    stream = kwargs.get("stream", False)
    if not stream and "generation_stream" in parameters:
        kwargs.setdefault("generation_stream", generation_stream)
    segments = model.generate(audio, **kwargs)

    # Models accepting **kwargs may ignore stream and return a complete transcript.
    if stream and not hasattr(segments, "text"):
        all_segments = []
        accumulated_text = ""
        pending_text = ""
        pending_is_final = False
        language = "en"
        prompt_tokens = 0
        generation_tokens = 0
        for result in segments:
            # Voxtral Realtime yields plain text deltas without timing or language.
            if isinstance(result, str):
                accumulated_text += result
                pending_text += result
                language = None
                continue

            # Accumulate text (handles both incremental and cumulative streaming)
            accumulated_text += result.text
            pending_text += result.text
            pending_is_final = pending_is_final or result.is_final
            language = result.language

            # Untimed text is committed when the model emits a timed boundary.
            # Qwen3-ASR exposes coarse chunk boundaries because generated tokens
            # do not carry real audio alignment.
            if result.start_time is not None and result.end_time is not None:
                if pending_text or result.is_final:
                    all_segments.append(
                        {
                            "text": pending_text,
                            "start": result.start_time,
                            "end": result.end_time,
                            "is_final": result.is_final,
                        }
                    )
                pending_text = ""
                pending_is_final = False

            # Extract token counts from results (final result has cumulative totals)
            if hasattr(result, "prompt_tokens") and result.prompt_tokens > 0:
                prompt_tokens = result.prompt_tokens
            if hasattr(result, "generation_tokens") and result.generation_tokens > 0:
                generation_tokens = result.generation_tokens

        if pending_text:
            if format in {"srt", "vtt"}:
                raise ValueError("Cannot write untimed streaming text as SRT or VTT")
            all_segments.append(
                {
                    "text": pending_text,
                    "start": None,
                    "end": None,
                    "is_final": pending_is_final,
                }
            )

        stream_end_time = time.time()
        stream_duration = stream_end_time - start_time
        segments = STTOutput(
            text=accumulated_text.strip(),
            segments=all_segments,
            language=language,
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
            total_tokens=prompt_tokens + generation_tokens,
            total_time=stream_duration,
            prompt_tps=prompt_tokens / stream_duration if stream_duration > 0 else 0,
            generation_tps=(
                generation_tokens / stream_duration if stream_duration > 0 else 0
            ),
        )

    if verbose:
        if hasattr(segments, "text"):
            print("\033[94mTranscription:\033[0m\n")
            print(f"{segments.text[:500]}...\n")

        if hasattr(segments, "segments") and segments.segments is not None:
            print("\033[94mSegments:\033[0m\n")
            pprint(segments.segments[:3] + ["..."])

    end_time = time.time()

    if verbose:
        print("\n" + "=" * 10)
        print(f"\033[94mSaving file to:\033[0m ./{output_path}.{format}")
        print(f"\033[94mProcessing time:\033[0m {end_time - start_time:.2f} seconds")
        if isinstance(segments, STTOutput):
            print(
                f"\033[94mPrompt:\033[0m {segments.prompt_tokens} tokens, "
                f"{segments.prompt_tps:.3f} tokens-per-sec"
            )
            print(
                f"\033[94mGeneration:\033[0m {segments.generation_tokens} tokens, "
                f"{segments.generation_tps:.3f} tokens-per-sec"
            )
        print(f"\033[94mPeak memory:\033[0m {mx.get_peak_memory() / 1e9:.2f} GB")

    return segments


def _save_transcription(segments, output_path, format):
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    if format == "txt":
        save_as_txt(segments, output_path)
    elif format == "srt":
        save_as_srt(segments, output_path)
    elif format == "vtt":
        save_as_vtt(segments, output_path)
    elif format == "json":
        save_as_json(segments, output_path)


def main():
    args = parse_args()
    if args.output_path != "-":
        generate_transcription(**vars(args))
        return

    # Keep stdout available for the transcript, including when the model prints.
    with contextlib.redirect_stdout(sys.stderr):
        segments = _transcribe(**vars(args))
    _save_transcription(segments, args.output_path, args.format)


if __name__ == "__main__":
    main()
