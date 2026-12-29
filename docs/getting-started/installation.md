# Installation

## Quick Install

=== "pip"

    ```bash
    pip install mlx-audio
    ```

=== "uv (tool)"

    Install the CLI tools globally with uv:

    ```bash
    # Latest release from PyPI
    uv tool install --force mlx-audio --prerelease=allow
    ```

    Or install from the latest source:

    ```bash
    # Latest code from GitHub
    uv tool install --force git+https://github.com/Blaizzy/mlx-audio.git --prerelease=allow
    ```

## Manage downloaded models

When mlx-audio downloads a model from Hugging Face, it stores the snapshot in the
Hugging Face Hub cache. By default, snapshots are under
`~/.cache/huggingface/hub/models--<owner>--<repo>/snapshots/<commit>`. The same
cache is used when you run mlx-audio with `uvx`. uv stores the Python tool
environment separately.

`HF_HUB_CACHE` sets the cache directory directly. If it is unset, the Hub uses
the deprecated `HUGGINGFACE_HUB_CACHE` if set, or `$HF_HOME/hub` otherwise.
`HF_HOME` defaults to `$XDG_CACHE_HOME/huggingface` when `XDG_CACHE_HOME` is
set, or `~/.cache/huggingface` otherwise. Use the same cache settings for these
commands that you use to run mlx-audio.

List the cached models with their full repository IDs.

```bash
uvx --from huggingface_hub hf cache ls --filter type=model --no-truncate
```

Find the selected model's directory under the Hub cache. A model listed as
`model/<owner>/<repo>` uses the directory `models--<owner>--<repo>`. A model
without an owner uses `models--<repo>`.

Stop any processes using or downloading the model. Check the full path, then
remove that directory in your file manager or terminal. The command below
removes the CLI quick start's Whisper model from the default cache.

```bash
rm -r -- "$HOME/.cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo-asr-fp16"
```

This removes all cached revisions of that repository from the shared Hub cache.
mlx-audio downloads the missing model files the next time you load the model by
repository ID.

See the [Hugging Face cache guide](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache)
for details on the cache layout.

## Optional Extras

mlx-audio ships optional dependency groups so you only install what you need:

| Extra | What it includes |
|-------|-----------------|
| `tts` | Text-to-speech dependencies |
| `stt` | Speech-to-text dependencies |
| `sts` | Speech-to-speech dependencies |
| `docs` | MkDocs and API reference tooling |
| `all` | Everything (TTS + STT + STS) |
| `dev` | Development and testing tools |

Install extras with bracket syntax:

```bash
# TTS only
pip install "mlx-audio[tts]"

# STT only
pip install "mlx-audio[stt]"

# Everything
pip install "mlx-audio[all]"

# Documentation tooling
pip install "mlx-audio[docs]"
```

## Development Setup

Clone the repository and install in editable mode with dev dependencies:

```bash
git clone https://github.com/Blaizzy/mlx-audio.git
cd mlx-audio
pip install -e ".[dev]"
```

If you are working on the docs site, use:

```bash
pip install -e ".[dev,docs]"
```

## ffmpeg

ffmpeg is required for saving audio in **MP3**, **FLAC**, **Ogg**, or **Opus** format. WAV works without it.

In `audio_io.write()`, `format="vorbis"` is an alias for `format="ogg"`. Both write FLAC in Ogg. Neither encodes Vorbis.

=== "macOS (Homebrew)"

    ```bash
    brew install ffmpeg
    ```

=== "Ubuntu / Debian"

    ```bash
    sudo apt install ffmpeg
    ```

!!! tip
    If you only need WAV output, you can skip installing ffmpeg entirely.
