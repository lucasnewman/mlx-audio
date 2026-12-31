# Inworld Voice Isolator

Separate the voice in a recording from the noise and music around it on Apple
Silicon with the [Inworld Voice Isolator](https://huggingface.co/inworld/voice-isolator).
The model runs at 48 kHz full band and comes as two checkpoints: one for
recorded audio and a causal one for live audio.

Follow the [MLX Audio installation instructions](../../../../README.md#installation)
before running the examples below.

## Python

Load the model and save the isolated voice:

```python
from mlx_audio import audio_io
from mlx_audio.sts import load

model = load("inworld/voice-isolator")
result = model.generate("noisy.wav")
audio_io.write("voice.wav", result.audio, result.sample_rate)
```

The output keeps the input sample rate and number of channels. For a NumPy or
MLX array, provide its sample rate:

```python
audio, sample_rate = audio_io.read("noisy.wav")
result = model.generate(audio, sample_rate=sample_rate)
```

Arrays use `[samples]` for mono or `[samples, channels]` for multichannel audio.
Each channel is isolated independently. To keep what was removed as well, ask
for the background, which is the input minus the voice:

```python
result = model.generate("noisy.wav", background=True)
audio_io.write("background.wav", result.audios["background"], result.sample_rate)
```

## Command line

```bash
python -m mlx_audio.sts.generate \
  --model inworld/voice-isolator \
  --audio noisy.wav --output-path voice.wav
```

Add `--gen-kwargs '{"background": true}'` to also write `voice_background.wav`.

## Streaming

The realtime checkpoint is causal. `mode="streaming"` loads it, and `generate`
then runs the stream over the file, exactly as a live session would:

```python
model = load("inworld/voice-isolator", mode="streaming")
result = model.generate("noisy.wav", lookahead_frames=2)
```

```bash
python -m mlx_audio.sts.generate \
  --model inworld/voice-isolator --model-kwargs '{"mode": "streaming"}' \
  --audio noisy.wav --output-path voice.wav --gen-kwargs '{"lookahead_frames": 2}'
```

For audio that arrives in pieces, open a session. Push mono float32 samples at
48 kHz in pieces of any size; each push returns the samples that became final:

```python
stream = model.stream(lookahead_frames=2)
for piece in microphone_pieces:        # NumPy arrays at 48 kHz
    play(stream.push(piece))
play(stream.flush())
```

The realtime checkpoint defaults to zero look-ahead, with 2048 samples
(42.7 ms) of analysis latency. Choosing 2 or 4 frames adds 20 or 40 ms.
`stream.latency_seconds` reports the total. Each stream keeps its own setting,
so you can run multiple streams with different look-aheads on the same model.

## Options

| Python option | Default | Purpose |
| --- | --- | --- |
| `sample_rate` | Read from the file | Required for array input. |
| `output_sample_rate` | The input rate | Return the voice at this rate instead. |
| `chunk_seconds` | The checkpoint's (8 s) | Offline: length of each render chunk. Smaller chunks use less memory and give the model less context. |
| `overlap_seconds` | The checkpoint's (2 s) | Offline: how much two chunks overlap and crossfade. |
| `lookahead_frames` | `0` | Streaming: frames of look-ahead, one of the checkpoint's trained positions. |
| `background` | `False` | Also return the removed audio as `audios["background"]`. |

`model.stream()` also takes `block_frames` (frames computed together; tunes
throughput, not latency), `window_frames` and `crossfade_frames` (the time
attention restarts every 600 frames with a 200-frame crossfade by default,
which keeps long sessions from drifting; `window_frames=0` turns this off).

## Loading

| `load(...)` argument | Loads |
| --- | --- |
| `"inworld/voice-isolator"` | The offline checkpoint, `denoiser.safetensors`. |
| `"inworld/voice-isolator", mode="streaming"` | The realtime checkpoint, `denoiser_realtime.safetensors`. |
| A folder holding those files | The file for `mode`. |
| A path to either `.safetensors` file | That file. |

The release stores each checkpoint's architecture in the file's metadata and
has no `config.json`, so the original files load directly and there is nothing
to convert.

Keep the weights in float32. On M5, MLX multiplies float32 matrices with TF32
products by default, which moves the output about 65 dB below the signal away
from the PyTorch reference; no audible difference was found. For full float32
computation, which matches the reference to rounding, prefix inference
commands with `MLX_ENABLE_TF32=0`.

## License

Copyright 2026 Inworld AI. Code and weights are released under the
[Apache-2.0 license](https://huggingface.co/inworld/voice-isolator/blob/main/LICENSE).
