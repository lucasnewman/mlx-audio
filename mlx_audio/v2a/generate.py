"""Generate the soundtrack for a video."""

from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional, Union

import mlx.nn as nn
import numpy as np

from mlx_audio.audio_io import write as audio_write

from .utils import load_model


def _check_distinct_paths(*paths: Path | None) -> None:
    resolved = [path.resolve() for path in paths if path is not None]
    for a, b in combinations(resolved, 2):
        if a == b or (a.exists() and b.exists() and a.samefile(b)):
            raise ValueError(
                f"Input and output paths must be different files: {a} and {b}"
            )


def mux(
    video: Union[str, Path],
    audio: np.ndarray,
    sample_rate: int,
    output: Path,
    *,
    start: float = 0.0,
):
    """Copy the full picture and place the AAC soundtrack at the video-relative start."""
    video = Path(video).expanduser()
    output = Path(output).expanduser().resolve()
    _check_distinct_paths(video, output)
    # Publish only after both streams are finalized. A failed encode leaves
    # an existing destination intact.
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        _write_muxed_video(video, audio, sample_rate, staged, start)
        staged.replace(output)


def _write_muxed_video(
    video: Path, audio: np.ndarray, sample_rate: int, output: Path, start: float
):
    import av

    audio = np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)
    with av.open(str(video)) as src, av.open(str(output), "w") as dst:
        v_in = src.streams.video[0]
        if hasattr(dst, "add_stream_from_template"):
            v_out = dst.add_stream_from_template(v_in)
        else:  # PyAV < 14
            v_out = dst.add_stream(template=v_in)
        a_out = dst.add_stream("aac", rate=sample_rate, layout="mono")
        # Rebase the copied picture to the same timeline used by --start.
        origin = v_in.start_time
        for packet in src.demux(v_in):
            if not packet.size:
                continue
            if packet.pts is not None:
                if origin is None:
                    origin = packet.pts
                packet.pts -= origin
            if packet.dts is not None and origin is not None:
                packet.dts -= origin
            packet.stream = v_out
            dst.mux(packet)
        offset = round(start * sample_rate)
        hop = 1024
        for i in range(0, len(audio), hop):
            frame = av.AudioFrame.from_ndarray(
                audio[None, i : i + hop], format="flt", layout="mono"
            )
            frame.sample_rate = sample_rate
            frame.time_base = Fraction(1, sample_rate)
            frame.pts = offset + i
            for packet in a_out.encode(frame):
                dst.mux(packet)
        for packet in a_out.encode(None):
            dst.mux(packet)


def generate_audio(
    video: Union[str, Path],
    model: Union[str, Path, nn.Module],
    prompt: str = "",
    output_path: Union[str, Path] = "foley.wav",
    mux_path: Optional[Union[str, Path]] = None,
    verbose: bool = True,
    **kwargs: Any,
) -> Path:
    """Generate audio for ``video``, write it to ``output_path`` and, if
    ``mux_path`` is given, also write the video with the new soundtrack."""
    video = Path(video).expanduser()
    destination = Path(output_path).expanduser()
    mux_destination = Path(mux_path).expanduser() if mux_path is not None else None
    _check_distinct_paths(video, destination, mux_destination)
    if isinstance(model, (str, Path)):
        model = load_model(model)
    result = next(iter(model.generate(str(video), prompt, verbose=verbose, **kwargs)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    audio_write(destination, result.audio, result.sample_rate)
    if verbose:
        print(
            f"Saved: {destination} ({result.audio_duration}, "
            f"{result.processing_time_seconds:.1f} s, "
            f"peak {result.peak_memory_usage:.1f} GB)"
        )
    if mux_destination is not None:
        mux_destination.parent.mkdir(parents=True, exist_ok=True)
        mux(
            video,
            np.asarray(result.audio),
            result.sample_rate,
            mux_destination,
            start=kwargs.get("start", 0.0),
        )
        if verbose:
            print(f"Saved: {mux_destination}")
    return destination


def configure_parser() -> argparse.ArgumentParser:
    """Build the video-to-audio command-line parser."""
    parser = argparse.ArgumentParser(
        description="Generate sound effects (foley) for a video"
    )
    parser.add_argument(
        "--model", required=True, help="Hugging Face repo ID or local model path"
    )
    parser.add_argument("--video", required=True, help="Input video file")
    parser.add_argument(
        "--prompt", default="", help="What the sound should be, e.g. 'rain on a roof'"
    )
    parser.add_argument(
        "--negative-prompt", default=None, help="Sounds to steer away from"
    )
    parser.add_argument(
        "--start", type=float, default=0.0, help="Start time in the video (seconds)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Seconds to generate, to the end of the video when omitted",
    )
    parser.add_argument("--steps", type=int, default=50, help="Sampling steps")
    parser.add_argument(
        "--guidance", type=float, default=4.5, help="Classifier-free guidance scale"
    )
    parser.add_argument(
        "--solver",
        choices=("euler", "ab2"),
        default="euler",
        help="euler (upstream) or ab2 (second order, fewer steps)",
    )
    parser.add_argument(
        "--cfg-until",
        type=float,
        default=1.0,
        help="Fraction of steps that use guidance (later ones run unguided)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Shortcut for --solver ab2 --steps 30 --cfg-until 0.8",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--output", type=Path, default=Path("foley.wav"), help="Output audio path"
    )
    parser.add_argument(
        "--mux",
        type=Path,
        default=None,
        help="Copy the full video with generated audio placed at --start",
    )
    parser.add_argument("--quiet", action="store_true", help="Print nothing")
    return parser


def main() -> None:
    """Run video-to-audio generation from command-line arguments."""
    args = configure_parser().parse_args()
    kwargs = {
        "start": args.start,
        "duration": args.duration,
        "steps": args.steps,
        "guidance": args.guidance,
        "solver": args.solver,
        "cfg_until": args.cfg_until,
        "seed": args.seed,
    }
    if args.fast:
        kwargs.update(solver="ab2", steps=30, cfg_until=0.8)
    if args.negative_prompt is not None:
        kwargs["negative_prompt"] = args.negative_prompt
    generate_audio(
        video=args.video,
        model=args.model,
        prompt=args.prompt,
        output_path=args.output,
        mux_path=args.mux,
        verbose=not args.quiet,
        **kwargs,
    )


if __name__ == "__main__":
    main()
