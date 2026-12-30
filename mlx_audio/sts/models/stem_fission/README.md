# Stem Fission

[Stem Fission](https://github.com/facebookresearch/stem-fission) splits a song into
vocals, drums, bass, and other instruments. You can also use it to separate a vocal
recording into dry vocals and reverb.

Use a mono or stereo recording. Each output track (stem) is stereo and keeps the
input's sample rate and duration.

## Split a song

```bash
mlx_audio.sts.generate \
  --model vanch007/stem-fission-v1-Small-mlx-fp16 \
  --audio song.wav \
  --output-path separated/song.wav
```

The command creates `separated/` and uses the filename in `--output-path` to
name the four WAV files.

- `song_vocals.wav`
- `song_drums.wav`
- `song_bass.wav`
- `song_other.wav`

To save only the vocals, add `--gen-kwargs '{"stems": ["vocals"]}'`.

## Remove reverb from vocals

Start with a vocal recording or the `song_vocals.wav` stem from the previous step.

```bash
mlx_audio.sts.generate \
  --model vanch007/stem-fission-dereverb-v1-Large-mlx-fp16 \
  --audio separated/song_vocals.wav \
  --output-path separated/voice.wav
```

The dry vocals are in `separated/voice_vocals.wav`. The removed reverb is in
`separated/voice_reverb.wav`.

## Models and options

MLX Audio downloads the selected model from Hugging Face on first use. You can
also pass a local model directory in place of the model ID.

| Model ID | Available stems | Default quality |
|---|---|---|
| [`vanch007/stem-fission-v1-Small-mlx-fp16`](https://huggingface.co/vanch007/stem-fission-v1-Small-mlx-fp16) | `vocals`, `drums`, `bass`, `other` | `medium` |
| [`vanch007/stem-fission-v1-Large-mlx-fp16`](https://huggingface.co/vanch007/stem-fission-v1-Large-mlx-fp16) | `vocals`, `drums`, `bass`, `other` | `highest` |
| [`vanch007/stem-fission-dereverb-v1-Large-mlx-fp16`](https://huggingface.co/vanch007/stem-fission-dereverb-v1-Large-mlx-fp16) | `vocals`, `reverb` | `highest` |

Omit `stems` to get all available tracks. Set `quality` to `medium`, `high`, or
`highest`. For example, to save just the drums and bass from a song, add
`--gen-kwargs '{"stems": ["drums", "bass"], "quality": "high"}'`.

## Python

```python
from mlx_audio import audio_io
from mlx_audio.sts.models.stem_fission import StemFission

model = StemFission.from_pretrained("vanch007/stem-fission-v1-Large-mlx-fp16")
result = model.generate("song.wav", stems=["vocals"], quality="medium")
audio_io.write("vocals.wav", result.audios["vocals"], result.sample_rate)
```

For NumPy or MLX arrays, pass the sample rate alongside the audio. Both methods
accept normalized floating-point samples or integer PCM.

| Method | Input shape | Output for each stem |
|---|---|---|
| `model.generate(audio, sample_rate)` | `[samples]` or `[samples, channels]` | `result.audios[name]` has shape `[samples, 2]` |
| `model.separate(audio, sample_rate)` | `[channels, samples]` | The returned dictionary maps each name to an array of shape `[2, samples]` |

## License

Meta FAIR's [Stem Fission code](https://github.com/facebookresearch/stem-fission/blob/main/LICENSE)
and [original weights](https://huggingface.co/facebook/stem-fission) use the MIT license.
The audio encoder is based on [PupuM2D](https://github.com/sizigi/PupuM2D), also licensed under MIT.
