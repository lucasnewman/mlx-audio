# ACE Music V1 Flash

ACE Music generates 48 kHz stereo music from a caption and optional lyrics.
Install the music dependencies with `pip install 'mlx-audio[music]'`.

```sh
python -m mlx_audio.music.generate \
  --model ACE-Music/ACE-Music-V1-Flash \
  --caption "Warm acoustic guitar and brushed drums" \
  --duration 30 --seed 42 --output music.wav
```

```python
from mlx_audio.music import load

model = load("ACE-Music/ACE-Music-V1-Flash", weight_bits=8)
for result in model.generate(text="Warm acoustic guitar", duration=35, seed=42):
    print(result.audio.shape, result.sample_rate, result.is_final_chunk)
```

Use `--lyrics-file` for vocals, `--generate-score` for an ABC score,
`--loop-depth` for one to three recurrent visits, and `--weight-bits` for
4-bit, 8-bit, or BF16 language-model and text-encoder weights.

The original checkpoint loads without conversion. The runtime uses MLX-Audio's
own language-model components and does not require `mlx-lm` or `mlx-vlm`.

See the [model guide](https://github.com/Neywa-Labs/mlx-audio/blob/main/mlx_audio/music/models/ace_music/README.md)
for streaming behavior and all controls.
