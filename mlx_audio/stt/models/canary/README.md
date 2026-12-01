# Canary

MLX implementation of NVIDIA's Canary-1B-v2, a multilingual ASR model supporting transcription and translation across 25 EU languages plus Russian and Ukrainian.

## Python Usage

```python
from mlx_audio.stt import load

# Pass a Hugging Face repo ID or a local checkpoint directory.
model = load("qfuxa/canary-mlx")

# Transcribe English audio
result = model.generate("audio.wav", source_lang="en", target_lang="en")
print(result.text)

# Transcribe German audio
result = model.generate("audio.wav", source_lang="de", target_lang="de")
print(result.text)

# Translate English audio to German
result = model.generate("audio.wav", source_lang="en", target_lang="de")
print(result.text)
```

## Supported Languages

Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Slovak, Slovenian, Spanish, Swedish, Russian, Ukrainian.

## Architecture

- FastConformer encoder (32 layers, reused from Parakeet)
- Transformer decoder with cross-attention (8 layers)
- SentencePiece tokenizer (16,384 tokens)
- 16kHz audio input with per-feature normalized mel spectrogram

## Weight Conversion

Pass either of these preconverted community checkpoint IDs to
`mlx_audio.stt.load`.

- [`qfuxa/canary-mlx`](https://huggingface.co/qfuxa/canary-mlx) (full precision)
- [`Mediform/canary-1b-v2-mlx-q8`](https://huggingface.co/Mediform/canary-1b-v2-mlx-q8)
  (8-bit quantized)

### Convert the NVIDIA checkpoint

Use the pinned [community conversion script](https://github.com/QuentinFuxa/canary-mlx/blob/68c5d8a4f5f4e8e394b8ef6159788573972cb350/convert_nemo.py)
with the original [NVIDIA `canary-1b-v2.nemo` archive](https://huggingface.co/nvidia/canary-1b-v2/blob/d455706339a6b32e1aa40f82c713a482a0c938e2/canary-1b-v2.nemo).
Run these commands in an empty working directory with at least 17 GB of free
space for the archive, extracted files, and converted model. The converter runs
on the CPU and memory-maps its input weights to reduce RAM use. If you run out
of memory, use one of the preconverted checkpoints above.

```sh
python -m pip install "torch>=2.7" numpy pyyaml safetensors
curl -fL -o convert_nemo.py \
  https://raw.githubusercontent.com/QuentinFuxa/canary-mlx/68c5d8a4f5f4e8e394b8ef6159788573972cb350/convert_nemo.py
curl -fL -o canary-1b-v2.nemo \
  https://huggingface.co/nvidia/canary-1b-v2/resolve/d455706339a6b32e1aa40f82c713a482a0c938e2/canary-1b-v2.nemo
mkdir canary_untared
tar -xf canary-1b-v2.nemo -C canary_untared
python - <<'PY'
from torch.utils.serialization import config

import convert_nemo

config.load.mmap = True
convert_nemo.main()
PY
```

The script writes `config.json`, `model.safetensors`, and `tokenizer.model`
to `model/`. With MLX Audio installed, load that directory by passing
`model_type="canary"` explicitly.

```python
from mlx_audio.stt import load

model = load("./model", model_type="canary", strict=True)
```

### Supported checkpoint layouts

The loader auto-detects and supports two on-disk layouts:

- **NeMo-native** – raw NeMo weight names (`transf_decoder._decoder.layers.*`,
  `log_softmax.mlp.layer0.*`) with PyTorch conv layout. Conv kernels are
  transposed to MLX's `(out, *kernel, in)` order on load.
- **MLX-native** – conversions that already store MLX tensor layouts and use
  flattened names (`transf_decoder.layers.N.first_sub_layer.linear_q`,
  `head.classifier`, `transf_decoder.token_embedding`). Conv kernels are loaded
  as-is. Both community checkpoints above use this layout.

The SentencePiece tokenizer is loaded from a `tokenizer.model` file, a
`tokens.txt` mapping, or — when neither is present — from a base64 blob embedded
in `config.json` under `tokenizer.model_base64`. 8-bit quantized checkpoints
(with a `"quantization"` block in `config.json`) are loaded transparently.
