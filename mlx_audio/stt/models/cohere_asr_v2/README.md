# Cohere Transcribe 2

Native MLX inference for Cohere's Conformer encoder and Transformer decoder,
including automatic language selection, verbatim or clean transcripts, and
word timestamps from the CTC and word-boundary heads.

| Checkpoint | Parameters |
| --- | --- |
| [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2.15B |
| [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 0.45B |

Both checkpoints load directly from Hugging Face without conversion. Supported
languages are Arabic, German, Greek, English, Spanish, French, Italian,
Japanese, Korean, Dutch, Polish, Portuguese, Vietnamese, and Chinese.

## Python

```python
from mlx_audio.stt import load

model = load("CohereLabs/cohere-transcribe-2.0-nano")
result = model.generate(
    "audio.wav",
    language="en",          # "auto" or None lets the model select the language
    transcript_mode="clean",  # "verbatim" preserves fillers and repetitions
    word_timestamps=True,
)
print(result.text)
for segment in result.segments:
    for word in segment["words"]:
        print(word["word"], word["start"], word["end"])
```

Input arrays can be NumPy or MLX arrays; pass `sample_rate` when they are not
16 kHz. Files are resampled automatically. Long audio is split near quiet points
in 35-second windows. Segment and word times are in seconds relative to the
original recording. `max_tokens` limits each chunk's generated tokens.

If word alignment stops before the transcript ends, the model retries each
decoded chunk independently. It uses the retry only if every chunk aligns
without errors or overlapping word times. Otherwise, `unaligned_words` and
`alignment_error` describe the incomplete alignment.

This port uses greedy, sequential decoding. Automatic language selection does
not return a detected language label. Batched decoding, beam search, and a
standalone forced-alignment API are not implemented.

## CLI

```bash
python -m mlx_audio.stt.generate \
  --model CohereLabs/cohere-transcribe-2.0-nano \
  --audio audio.wav \
  --output-path transcript \
  --format json \
  --language auto \
  --gen-kwargs '{"transcript_mode": "verbatim", "word_timestamps": true}'
```

## Local conversion

```bash
python -m mlx_audio.convert \
  --hf-path CohereLabs/cohere-transcribe-2.0-nano \
  --mlx-path ./cohere-transcribe-2.0-nano-4bit \
  --model-domain stt --dtype bfloat16 --quantize --q-bits 4
```

Load the output directory with the same `load()` API. The alignment heads stay
in float32 and are excluded from quantization. The loader ignores
`fp8_scales.safetensors`, which contains calibration data for other runtimes,
and supports single-file and sharded MLX checkpoints.

## Sources and license

The model and reference implementation are released under Apache 2.0. This port
adapts the [Transformers Cohere ASR v2 implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/cohere_asr_v2)
and reuses MLX Audio's Cohere audio frontend. See the linked model cards for
model details and limitations.
