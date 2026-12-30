# Stem Fission (MLX)

Pure Apple Silicon MLX port of Meta FAIR's [Stem Fission](https://github.com/facebookresearch/stem-fission)
(`arXiv:2612.27694`, MIT License) for studio-grade 4-stem music source separation (`vocals`, `drums`, `bass`, `other`)
and vocal dereverberation (`vocals`, `reverb`) without PyTorch or TorchCodec at inference time.

## Supported Official Models

Official PyTorch checkpoints live at [`facebook/stem-fission`](https://huggingface.co/facebook/stem-fission). Pre-converted MIT `float16` MLX checkpoints are available on Hugging Face for zero-PyTorch inference:

| Model | Stems | Params | Official `.pt` | MLX `float16` Repo | Default Quality |
|---|---|---:|---:|---|---|
| `v1-Small` | `vocals`, `drums`, `bass`, `other` | 444M | 1.8 GB | [`vanch007/stem-fission-v1-Small-mlx-fp16`](https://huggingface.co/vanch007/stem-fission-v1-Small-mlx-fp16) (`846 MB`) | `medium` (1 pass, 2× overlap) |
| `v1-Large` | `vocals`, `drums`, `bass`, `other` | 1.034B | 4.1 GB | [`vanch007/stem-fission-v1-Large-mlx-fp16`](https://huggingface.co/vanch007/stem-fission-v1-Large-mlx-fp16) (`1.97 GB`) | `highest` (3 passes, 4× overlap) |
| `dereverb-v1-Large` | `vocals`, `reverb` | 909M | 3.6 GB | [`vanch007/stem-fission-dereverb-v1-Large-mlx-fp16`](https://huggingface.co/vanch007/stem-fission-dereverb-v1-Large-mlx-fp16) (`1.73 GB`) | `highest` (1 pass, 4× overlap) |

The `other` stem of `v1-Large` and the `reverb` stem of `dereverb-v1-Large` are residual outputs computed as the mixture minus the predicted stem(s).

## Quick Start (Zero PyTorch)

### CLI Usage

```bash
mlx_audio.sts.generate \
  --model vanch007/stem-fission-v1-Small-mlx-fp16 \
  --audio song.wav \
  --output-path separated/song.wav \
  --gen-kwargs '{"quality": "medium"}' \
  --verbose
```

### Python Usage

```python
from mlx_audio.sts.models.stem_fission import StemFission

model = StemFission.from_pretrained("vanch007/stem-fission-v1-Small-mlx-fp16")
result = model.generate("song.wav", quality="medium")
# result.audios maps stem name -> [samples, 2] stereo mx.array at input sample rate
```

`generate` returns an `STSOutput` and accepts a file path or a samples-first array with a `sample_rate`. For a channels-first array, use `separate`. Both methods accept normalized floating-point samples or integer PCM.

On `v1-Large`, requesting only `vocals` skips the drums and bass separators. Requesting `other` runs all three separators to compute the residual.

```python
from mlx_audio import audio_io
from mlx_audio.sts.models.stem_fission import StemFission

model = StemFission.from_pretrained("vanch007/stem-fission-v1-Large-mlx-fp16")
audio, sample_rate = audio_io.read("song.wav", dtype="float32", always_2d=True)
stems = model.separate(audio.T, sample_rate, stems=["vocals"], quality="medium")
vocals = stems["vocals"]  # [2, samples]
```

## Convert Official Weights

Conversion requires PyTorch once to read `.pt` files; runtime MLX inference requires zero PyTorch/TorchCodec:

```bash
python -m mlx_audio.sts.models.stem_fission.convert \
  --model v1-Small \
  --weights-dir ./weights \
  --output-dir ./models/stem-fission-v1-Small-fp16 \
  --dtype float16 \
  --download
```

## M3 Max 128GB Summary

These measurements predate the switch to MLX's native `nn.RMSNorm`.

| Model (`float16`) | Clip / Preset | Time | `x RT` | Peak Metal | Peak RSS |
|---|---|---:|---:|---:|---:|
| `v1-Small` | `30s` / `medium` (4 stems) | `11.02s` | `2.72×` | `4.93 GB` | `1.18 GB` |
| `v1-Small` | `3min` / `medium` (4 stems) | `54.69s` | `3.29×` | `5.03 GB` | `1.96 GB` |
| `v1-Large` | `30s` / `medium` (4 stems) | `124.08s` | `0.24×` | `10.09 GB` | `2.24 GB` |
| `v1-Large` | `30s` / `medium` (`vocals` only) | `46.47s` | `0.65×` | `10.07 GB` | `2.17 GB` |
| `dereverb-v1-Large` | `30s` / `medium` (2 stems) | `32.70s` | `0.92×` | `9.80 GB` | `1.90 GB` |

- On one eight-second `v1-Small` clip, per-stem SNR against PyTorch CPU `float32` was **55–63 dB** for `float16` and **33–42 dB** for `bfloat16`. This measures agreement with the reference model. Separation quality requires comparison with ground-truth stems.
- Both formats use two bytes per weight. Within their shared normal range, `float16` has three more fraction bits, reducing rounding error in weights and activations. RMSNorm computes the mean square in `float32` for both formats, which keeps `eps=1e-24` from rounding to zero in `float16`.
- On `v1-Small` (`30s`, `medium`), Pure MLX `fp16` (`11.02s`) is **`1.25×` faster** than PyTorch MPS `fp16` (`13.80s`) and faster than PyTorch MPS `bf16` (`11.94s`).

## License

Code and official weights are MIT-licensed. The audio encoder derives from [PupuM2D](https://github.com/sizigi/PupuM2D) (also MIT).
