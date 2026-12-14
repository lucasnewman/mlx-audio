# ACE Music V1 Flash

Native MLX inference for [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
on Apple silicon. A looped Qwen3.5 language model generates a plan, an optional ABC
score, and 25 music tokens per second. The diffusion model and spectral decoder
produce 48 kHz stereo audio. Empty lyrics produce an instrumental.

## Install and load

From this checkout:

```sh
pip install -e '.[music]'
```

Loading downloads only the native `lm/`, `dit/`, and `decoder/` components into the
Hugging Face cache (about 10.5 GB). A local snapshot directory can also be used.
The original BF16 checkpoint loads directly without conversion or remote Python
code. By default, the loader quantizes the LM and both DiT text encoders to 8 bits
in memory. The diffusion backbone stays in BF16 and the audio decoder uses FP16.

The runtime reuses MLX-Audio's own Qwen3.5 layers, caches, recurrent kernels, and
token generator under `mlx_audio.lm`. Neither `mlx-lm` nor `mlx-vlm` is required.

## CLI

```sh
python -m mlx_audio.music.generate \
  --model ACE-Music/ACE-Music-V1-Flash \
  --caption "Warm acoustic guitar, brushed drums, and a gentle piano melody" \
  --duration 30 --seed 42 \
  --output outputs/acoustic.wav --verbose
```

Add `--lyrics-file lyrics.txt` or `--lyrics` for vocals. The planner usually
selects the vocal language; `--language en` overrides it. The optional language
identifier supplies a language when the plan omits one.

- `--duration`: 1–600 seconds, default 30. This is a token ceiling; the model can
  finish sooner. Duration is rounded down to the 25 Hz music-token grid.
- `--steps`: AB3 solver intervals, default 15 (16 model evaluations).
- `--cfg-scale`: diffusion guidance scale, default 1.0.
- `--weight-bits`: 4, 8 (default), or 16 for BF16 LM and text-encoder weights.
- `--loop-depth`: 1, 2, or 3 recurrent visits; default 2 from the checkpoint.
- `--generate-score`: generate an ABC score before the music tokens. If the score
  ends early, generation keeps complete bars or continues without a score when
  there are none.
- `--score-file score.abc`: condition music on a supplied ABC score. Recognized
  tempo (`Q:`), meter (`M:`), and key (`K:`) headers override the planner's values.
- `--metadata-output result.json`: save the plan, score, conditions, music tokens,
  seed, and elapsed generation time.

The shared audio writer supports WAV and, with ffmpeg, FLAC and other formats.
For the upstream decoder's recommended direct-convolution path, prefix the command
with `MLX_CONV_WINOGRAD=0`. Negative prompts are not supported.

## Python and streaming

```python
from mlx_audio.music import load
from mlx_audio.music.generate import generate_music

model = load("ACE-Music/ACE-Music-V1-Flash", weight_bits=8, loop_depth=2)
path = generate_music(
    caption="A mellow jazz trio with upright bass, piano, and brushed drums",
    lyrics="",
    model=model,
    duration=35,
    seed=42,
    output_path="outputs/jazz.wav",
)
```

For streaming, iterate over the standard `GenerationResult` objects:

```python
for result in model.generate(text="Warm acoustic guitar", duration=35, seed=42):
    # Each [samples, 2] float32 chunk follows the preceding chunk exactly once.
    print(result.audio_samples["start_sample"], result.audio.shape)
    print(result.sample_rate, result.is_final_chunk)
```

`result.prompt` is a snapshot of the plan, score, conditions, seed, and music
tokens generated so far. The final chunk contains the entire token sequence.
Generation runs sequentially on one GPU. The first diffusion window contains up to
30.72 seconds; later windows overlap by 10.24 seconds, retaining a locked latent
prefix and crossfading decoded audio. The API supports one active request per
model. Close the generator to cancel before reusing the model.
