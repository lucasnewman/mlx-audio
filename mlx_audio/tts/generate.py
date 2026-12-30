import argparse
import inspect
import os
import re
import sys
from collections.abc import Iterable, Iterator
from os import PathLike
from typing import Any, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from mlx_audio.audio_io import write as audio_write
from mlx_audio.utils import load_audio, promote_bfloat16_audio

from .audio_player import AudioPlayer
from .utils import load_model


def detect_speech_boundaries(
    wav: np.ndarray,
    sample_rate: int,
    window_duration: float = 0.1,
    energy_threshold: float = 0.01,
    margin_factor: int = 2,
) -> Tuple[int, int]:
    """Detect the start and end points of speech in an audio signal using RMS energy.

    Args:
        wav: Input audio signal array with values in [-1, 1]
        sample_rate: Audio sample rate in Hz
        window_duration: Duration of detection window in seconds
        energy_threshold: RMS energy threshold for speech detection
        margin_factor: Factor to determine extra margin around detected boundaries

    Returns:
        tuple: (start_index, end_index) of speech segment

    Raises:
        ValueError: If the audio contains only silence
    """
    window_size = int(window_duration * sample_rate)
    margin = margin_factor * window_size
    step_size = window_size // 10

    # Create sliding windows using stride tricks to avoid loops
    windows = sliding_window_view(wav, window_size)[::step_size]

    # Calculate RMS energy for each window
    energy = np.sqrt(np.mean(windows**2, axis=1))
    speech_mask = energy >= energy_threshold

    if not np.any(speech_mask):
        raise ValueError("No speech detected in audio (only silence)")

    start = max(0, np.argmax(speech_mask) * step_size - margin)
    end = min(
        len(wav),
        (len(speech_mask) - 1 - np.argmax(speech_mask[::-1])) * step_size + margin,
    )

    return start, end


def remove_silence_on_both_ends(
    wav: np.ndarray,
    sample_rate: int,
    window_duration: float = 0.1,
    volume_threshold: float = 0.01,
) -> np.ndarray:
    """Remove silence from both ends of an audio signal.

    Args:
        wav: Input audio signal array
        sample_rate: Audio sample rate in Hz
        window_duration: Duration of detection window in seconds
        volume_threshold: Amplitude threshold for silence detection

    Returns:
        np.ndarray: Audio signal with silence removed from both ends

    Raises:
        ValueError: If the audio contains only silence
    """
    start, end = detect_speech_boundaries(
        wav, sample_rate, window_duration, volume_threshold
    )
    return wav[start:end]


def hertz_to_mel(pitch: float) -> float:
    """
    Converts a frequency from the Hertz scale to the Mel scale.

    Parameters:
    - pitch: float or ndarray
        Frequency in Hertz.

    Returns:
    - mel: float or ndarray
        Frequency in Mel scale.
    """
    mel = 2595 * np.log10(1 + pitch / 700)
    return mel


def write_joined_audio(
    file_name: str,
    audio_chunks: list,
    sample_rate: int,
    audio_format: str,
) -> None:
    if not audio_chunks:
        return

    audio = (
        mx.concatenate(audio_chunks, axis=0)
        if len(audio_chunks) > 1
        else audio_chunks[0]
    )
    audio_write(file_name, audio, sample_rate, format=audio_format)


def _as_reference_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _collapse_reference_list(values: list[Any]) -> Any:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return values


def _model_accepts_ref_text(model: nn.Module) -> bool:
    try:
        return "ref_text" in inspect.signature(model.generate).parameters
    except (TypeError, ValueError):
        return False


def _model_preserves_ref_audio_paths(model: nn.Module) -> bool:
    return getattr(model, "preserve_ref_audio_path", False) is True


# Whitespace lets us check the preceding word for an ASCII sentence end.
# CJK punctuation ends a sentence without requiring whitespace.
_CJK_SUFFIX = re.compile(r"[。！？”’」』）]*")
_SENTENCE_END = re.compile(r"\s+|[。！？]" + _CJK_SUFFIX.pattern)


def iter_sentences(chunks: Iterable[str]) -> Iterator[str]:
    """Buffer streamed text chunks and yield each sentence once it is complete."""
    sentence = []
    word = []
    pending_cjk = False

    def flush() -> Iterator[str]:
        text = "".join(sentence).strip()
        sentence.clear()
        if re.search(r"\w", text):
            yield text

    for chunk in chunks:
        start = 0
        if pending_cjk:
            # A chunk can split a run of punctuation or its closing quotes.
            start = _CJK_SUFFIX.match(chunk).end()
            if start:
                sentence.append(chunk[:start])
            if start == len(chunk):
                continue
            yield from flush()
            pending_cjk = False

        for match in _SENTENCE_END.finditer(chunk, start):
            # Keep the last word across chunks so "3." + "5" stays together.
            word.append(chunk[start : match.start()])
            last_word = "".join(word)
            word.clear()
            separator = match.group()
            sentence.extend((last_word, separator))
            start = match.end()
            if start == len(chunk) and not separator.isspace():
                pending_cjk = True
                break
            if (
                separator.isspace()
                and "\n" not in separator
                and not last_word.rstrip("\"'”’»)]").endswith((".", "!", "?"))
            ):
                continue
            yield from flush()
        if start < len(chunk):
            word.append(chunk[start:])
    sentence.extend(word)
    yield from flush()


def _generate_from_text_stream(
    model: nn.Module,
    chunks: Iterator[str],
    gen_kwargs: dict,
    player: Optional[AudioPlayer],
) -> Iterator[Any]:
    """Run the model once per sentence, numbering segments across sentences."""
    offset = 0
    for sentence in iter_sentences(chunks):
        if gen_kwargs.get("verbose"):
            print(f"\033[94mText:\033[0m {sentence}")
        last_segment = -1
        for result in model.generate(**{**gen_kwargs, "text": sentence}):
            last_segment = max(last_segment, result.segment_idx)
            result.segment_idx += offset
            yield result
        offset += last_segment + 1
        # The next token may block. Play short sentences without waiting for it.
        if player is not None:
            player.start_if_buffered()


def generate_audio(
    text: Union[str, list[str], Iterator[str]],
    model: Optional[Union[str, nn.Module]] = None,
    max_tokens: Optional[int] = None,
    voice: Optional[str] = None,
    prompt: Optional[str] = None,
    instruct: Optional[str] = None,
    speed: float = 1.0,
    lang_code: str = "en",
    cfg_scale: Optional[float] = None,
    ddpm_steps: Optional[int] = None,
    sigma: Optional[float] = None,
    ref_audio: Optional[Union[str, list[str]]] = None,
    ref_text: Optional[Union[str, list[str]]] = None,
    stt_model: Optional[
        Union[str, nn.Module]
    ] = "mlx-community/whisper-large-v3-turbo-asr-fp16",
    output_path: Optional[str] = None,
    file_prefix: str = "audio",
    audio_format: str = "wav",
    join_audio: bool = False,
    play: bool = False,
    verbose: bool = True,
    temperature: Optional[float] = None,
    stream: bool = False,
    streaming_interval: float = 2.0,
    save: bool = False,
    use_zero_spk_emb: bool = False,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
    **kwargs,
) -> bool:
    """
    Generates audio from text using a specified TTS model.

    Voice and sampling options left as None use the model's defaults.

    Parameters:
    - text (str | list[str] | Iterator[str]): The input text to be converted to speech.
      An iterator or generator of text chunks (for example tokens streamed from
      an LLM) is split into sentences, and each sentence is spoken as it completes.
    - model (str): The TTS model to use.
    - voice (str): The voice style to use (also used as speaker for Qwen3-TTS models).
    - instruct (str): Instruction for emotion/style (CustomVoice) or voice description (VoiceDesign).
    - temperature (float): The temperature for the model.
    - max_tokens (int): Maximum number of tokens to generate.
    - top_p (float): Nucleus sampling threshold.
    - top_k (int): Top-k sampling cutoff.
    - repetition_penalty (float): Penalty for repeated tokens.
    - speed (float): Playback speed multiplier.
    - lang_code (str): The language code.
    - ref_audio (mx.array): Reference audio you would like to clone the voice from.
    - ref_text (str): Caption for reference audio.
    - stt_model_path (str): A mlx whisper model to use to transcribe.
    - output_path (str): Directory path where audio files will be saved.
    - file_prefix (str): The output file path without extension.
    - audio_format (str): Output audio format (e.g., "wav", "flac").
    - join_audio (bool): Whether to join multiple audio files into one.
    - play (bool): Whether to play the generated audio.
    - verbose (bool): Whether to print status messages.
    - save (bool): Whether to save streamed audio to a file when using stream mode.
    - model (object): A already loaded model.
    - stt_model (object): A already loaded stt model.
    Returns:
    - bool: True when generation produces audio and finishes without errors, False otherwise.
      The function writes audio to a file when not streaming, or when streaming with saving enabled.
    """
    player = None
    try:
        play = play or stream

        if model is None:
            raise ValueError("Model path or model instance must be provided.")

        if isinstance(model, str):
            # Load model
            model = load_model(model_path=model)

        ref_audio_values = _as_reference_list(ref_audio)
        ref_text_values = _as_reference_list(ref_text)
        if (
            ref_audio_values
            and ref_text_values
            and len(ref_text_values) != len(ref_audio_values)
        ):
            raise ValueError("ref_audio and ref_text lists must have the same length.")
        if len(ref_text_values) > 1 and not ref_audio_values:
            raise ValueError(
                "Multiple ref_text values require matching ref_audio values."
            )

        # Load reference audio for voice matching if specified. Some models own
        # reference preprocessing and should receive paths unchanged.
        if ref_audio_values:
            normalize = False
            if hasattr(model, "model_type") and model.model_type == "spark":
                normalize = True

            preserve_ref_paths = _model_preserves_ref_audio_paths(model)
            if preserve_ref_paths:
                loaded_ref_audio = []
                for ref_audio_item in ref_audio_values:
                    if isinstance(ref_audio_item, (str, PathLike)):
                        ref_audio_path = os.fspath(ref_audio_item)
                        if not os.path.exists(ref_audio_path):
                            raise FileNotFoundError(
                                f"Reference audio file not found: {ref_audio_path}"
                            )
                        loaded_ref_audio.append(ref_audio_path)
                    else:
                        loaded_ref_audio.append(ref_audio_item)
            else:
                loaded_ref_audio = []
                for ref_audio_item in ref_audio_values:
                    if isinstance(ref_audio_item, (str, PathLike)):
                        ref_audio_path = os.fspath(ref_audio_item)
                        if not os.path.exists(ref_audio_path):
                            raise FileNotFoundError(
                                f"Reference audio file not found: {ref_audio_path}"
                            )
                        loaded_ref_audio.append(
                            load_audio(
                                ref_audio_path,
                                sample_rate=model.sample_rate,
                                volume_normalize=normalize,
                            )
                        )
                    else:
                        loaded_ref_audio.append(ref_audio_item)
            ref_audio = _collapse_reference_list(loaded_ref_audio)

            if ref_text_values:
                ref_text = _collapse_reference_list(ref_text_values)
            elif (
                preserve_ref_paths
                and getattr(model, "requires_ref_text", False) is not True
            ):
                ref_text = None
            elif _model_accepts_ref_text(model):
                if stt_model is None:
                    raise ValueError(
                        "STT model path or model instance must be provided when "
                        "ref_text is missing."
                    )
                print("Ref_text not found. Transcribing ref_audio...")
                from mlx_audio.stt import load as load_stt_model

                if isinstance(stt_model, str):
                    stt_model = load_stt_model(stt_model)
                # Paths let STT load audio at its own sample rate. Keep normalized
                # audio so quiet references remain audible.
                transcribed_ref_text = [
                    stt_model.generate(
                        os.fspath(item)
                        if isinstance(item, (str, PathLike)) and not normalize
                        else audio
                    ).text
                    for item, audio in zip(ref_audio_values, loaded_ref_audio)
                ]

                del stt_model
                mx.clear_cache()
                ref_text = _collapse_reference_list(transcribed_ref_text)
                print(f"\033[94mRef_text:\033[0m {ref_text}")
            else:
                ref_text = None
        elif ref_text_values:
            ref_text = _collapse_reference_list(ref_text_values)

        # Load AudioPlayer
        player = AudioPlayer(sample_rate=model.sample_rate) if play else None

        # Handle output path
        if output_path:
            os.makedirs(output_path, exist_ok=True)
            file_prefix = os.path.join(output_path, file_prefix)

        if instruct is not None:
            print(f"\033[94mInstruct:\033[0m {instruct}")

        text_stream = isinstance(text, Iterator)
        print(
            f"\033[94mText:\033[0m {'(stream)' if text_stream else text}\n"
            f"\033[94mVoice:\033[0m {voice}\n"
            f"\033[94mSpeed:\033[0m {speed}x\n"
            f"\033[94mLanguage:\033[0m {lang_code}"
        )

        extra_kwargs = {
            key: value for key, value in kwargs.items() if value is not None
        }

        gen_kwargs = dict(
            text=text,
            speed=speed,
            lang_code=lang_code,
            ref_audio=ref_audio,
            ref_text=ref_text,
            verbose=verbose,
            stream=stream,
            streaming_interval=streaming_interval,
            instruct=instruct,
            use_zero_spk_emb=use_zero_spk_emb,
            **extra_kwargs,
        )
        gen_kwargs.update(
            {
                key: value
                for key, value in dict(
                    voice=voice,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                ).items()
                if value is not None
            }
        )
        if cfg_scale is not None:
            gen_kwargs["cfg_scale"] = cfg_scale
        if ddpm_steps is not None:
            gen_kwargs["ddpm_steps"] = ddpm_steps
        if prompt is not None:
            gen_kwargs["prompt"] = prompt
        if sigma is not None:
            gen_kwargs["sigma"] = sigma

        if text_stream:
            results = _generate_from_text_stream(model, text, gen_kwargs, player)
        else:
            results = model.generate(**gen_kwargs)

        save_streamed_audio = stream and save
        audio_list = []
        streamed_audio_chunks = []
        streamed_segment_audio = {}
        streamed_segment_sample_rates = {}
        file_name = f"{file_prefix}.{audio_format}"
        has_audio = False
        for i, result in enumerate(results):
            # Streaming models can yield an empty chunk to mark the end.
            audio = result.audio
            if audio.size == 0:
                continue
            audio = promote_bfloat16_audio(audio)
            has_audio = True

            if play:
                player.queue_audio(audio)

            if save_streamed_audio:
                if join_audio:
                    streamed_audio_chunks.append(audio)
                else:
                    segment_idx = result.segment_idx
                    if segment_idx not in streamed_segment_audio:
                        streamed_segment_audio[segment_idx] = []
                        streamed_segment_sample_rates[segment_idx] = result.sample_rate
                    streamed_segment_audio[segment_idx].append(audio)
            elif join_audio and not stream:
                audio_list.append(audio)
            elif not stream:
                file_name = f"{file_prefix}_{i:03d}.{audio_format}"
                audio_write(
                    file_name,
                    np.array(audio),
                    result.sample_rate,
                    format=audio_format,
                )
                print(f"✅ Audio successfully generated and saving as: {file_name}")

            if verbose:
                elapsed = result.processing_time_seconds
                print("==========")
                print(f"Duration:              {result.audio_duration}")
                if elapsed > 0:
                    print(f"Samples/sec:           {result.samples / elapsed:.1f}")
                if "tokens" in result.prompt:
                    prompt_stats = f"{result.prompt['tokens']} tokens"
                    if "tokens-per-sec" in result.prompt:
                        prompt_stats += (
                            f", {result.prompt['tokens-per-sec']:.1f} tokens-per-sec"
                        )
                    print(f"Prompt:                {prompt_stats}")
                print(f"Audio:                 {result.samples} samples")
                # Some models report speed (audio / elapsed) in real_time_factor.
                if result.samples > 0 and result.sample_rate > 0:
                    duration = result.samples / result.sample_rate
                    print(f"Real-time factor:      {elapsed / duration:.2f}")
                print(f"Processing time:       {elapsed:.2f}s")
                print(f"Peak memory usage:     {result.peak_memory_usage:.2f}GB")

        if not has_audio:
            print("No audio was generated.", file=sys.stderr)
            return False

        if save_streamed_audio and join_audio and streamed_audio_chunks:
            if verbose:
                print(f"Joining {len(streamed_audio_chunks)} streamed audio chunks")
            write_joined_audio(
                file_name,
                streamed_audio_chunks,
                model.sample_rate,
                audio_format,
            )
            print(f"✅ Audio successfully generated and saving as: {file_name}")
        elif save_streamed_audio and streamed_segment_audio:
            for segment_idx in sorted(streamed_segment_audio):
                file_name = f"{file_prefix}_{segment_idx:03d}.{audio_format}"
                audio_chunks = streamed_segment_audio[segment_idx]
                sample_rate = streamed_segment_sample_rates[segment_idx]
                if verbose:
                    print(
                        "Joining "
                        f"{len(audio_chunks)} streamed audio chunks for segment "
                        f"{segment_idx}"
                    )
                write_joined_audio(
                    file_name,
                    audio_chunks,
                    sample_rate,
                    audio_format,
                )
                print(f"✅ Audio successfully generated and saving as: {file_name}")
        elif join_audio and not stream and audio_list:
            if verbose:
                print(f"Joining {len(audio_list)} audio files")
            write_joined_audio(
                file_name,
                audio_list,
                model.sample_rate,
                audio_format,
            )
            if verbose:
                print(f"✅ Audio successfully generated and saving as: {file_name}")

        if play:
            player.wait_for_drain()
            player.stop()
            player = None

        return True
    except ImportError as e:
        print(f"Import error: {e}", file=sys.stderr)
        print(
            "This might be due to incorrect Python path. Check your project structure.",
            file=sys.stderr,
        )
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
    finally:
        if player is not None:
            player.flush()
    return False


def parse_args():
    parser = argparse.ArgumentParser(description="Generate audio from text using TTS.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path or repo id of the model",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Maximum number of tokens to generate (defaults to the model's value)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Text to generate (leave blank to input via stdin)",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=None,
        help="Voice/speaker name (defaults to the model's voice, if available)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional model-specific prompt prefix.",
    )
    parser.add_argument(
        "--instruct",
        "--instruction",
        type=str,
        default=None,
        help="Instruction for CustomVoice (emotion/style) or VoiceDesign (voice description)",
    )
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=0.5,
        help="Exaggeration factor for the voice",
    )
    parser.add_argument(
        "--cfg_scale",
        "--cfg-scale",
        type=float,
        default=None,
        help="Classifier-free guidance scale. Defaults to the model configuration.",
    )
    parser.add_argument(
        "--ddpm_steps",
        type=int,
        default=None,
        help="Override diffusion steps. Higher = better quality, slower (try 30-50).",
    )

    parser.add_argument("--speed", type=float, default=1.0, help="Speed of the audio")
    parser.add_argument(
        "--gen_duration",
        type=float,
        default=None,
        help="Optional model-specific generation duration in seconds.",
    )
    parser.add_argument(
        "--duration_multiplier",
        type=float,
        default=None,
        help="Optional model-specific automatic duration multiplier.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional model-specific generation step count.",
    )
    parser.add_argument(
        "--stg_scale",
        type=float,
        default=None,
        help="Optional model-specific spatiotemporal guidance scale.",
    )
    parser.add_argument(
        "--stg_block",
        type=int,
        default=None,
        help="Optional model-specific spatiotemporal guidance block.",
    )
    parser.add_argument(
        "--rescale_scale",
        default=None,
        help="Optional model-specific CFG rescale value.",
    )
    parser.add_argument(
        "--gender", type=str, default="male", help="Gender of the voice [male, female]"
    )
    parser.add_argument("--pitch", type=float, default=1.0, help="Pitch of the voice")
    parser.add_argument("--lang_code", type=str, default="en", help="Language code")
    parser.add_argument(
        "--output_path", type=str, default=None, help="Directory path for output files"
    )
    parser.add_argument(
        "--file_prefix", type=str, default="audio", help="Output file name prefix"
    )

    parser.add_argument("--verbose", action="store_true", help="Print verbose output")
    parser.add_argument(
        "--join_audio", action="store_true", help="Join all audio files into one"
    )
    parser.add_argument("--play", action="store_true", help="Play the output audio")
    parser.add_argument(
        "--audio_format", type=str, default="wav", help="Output audio format"
    )
    parser.add_argument(
        "--ref_audio",
        "--ref-audio",
        type=str,
        action="append",
        default=None,
        help="Path to reference audio. Repeat for multiple references.",
    )
    parser.add_argument(
        "--ref_text",
        "--ref-text",
        type=str,
        action="append",
        default=None,
        help="Caption for reference audio. Repeat to match repeated --ref_audio.",
    )
    parser.add_argument(
        "--stt_model",
        type=str,
        default="mlx-community/whisper-large-v3-turbo-asr-fp16",
        help="STT model to use to transcribe reference audio",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (defaults to the model's value)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="Optional model-specific sigma value (e.g., Ming Omni).",
    )
    parser.add_argument(
        "--use_zero_spk_emb",
        action="store_true",
        help="Optional model-specific zero speaker embedding mode (e.g., Ming Omni).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=None,
        help="Top-p sampling threshold (defaults to the model's value)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Top-k sampling cutoff (defaults to the model's value)",
    )
    parser.add_argument(
        "--min_p",
        type=float,
        default=None,
        help="Optional model-specific min-p sampling threshold.",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=None,
        help="Repetition penalty (defaults to the model's value)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the audio as segments during generation",
    )
    parser.add_argument(
        "--streaming_interval",
        type=float,
        default=2.0,
        help="The time interval in seconds for streaming segments",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save streamed audio to a file. Requires --stream.",
    )

    args = parser.parse_args()

    if args.save and not args.stream:
        parser.error("--save requires --stream")

    if args.text is None:
        if not sys.stdin.isatty():
            args.text = sys.stdin.read().strip()
        else:
            print("Please enter the text to generate:")
            args.text = input("> ").strip()

    return args


def main():
    args = parse_args()
    if not generate_audio(**vars(args)):
        sys.exit(1)


if __name__ == "__main__":
    main()
