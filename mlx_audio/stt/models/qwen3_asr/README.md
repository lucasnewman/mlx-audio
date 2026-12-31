# Qwen3-ASR & Qwen3-ForcedAligner

MLX implementations of Qwen3 speech models for transcription and word-level alignment.

## Available Models

| Model | Parameters | Description |
|-------|------------|-------------|
| [mlx-community/Qwen3-ASR-0.6B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit) | 0.6B | Speech recognition (8-bit quantized) |
| [mlx-community/Qwen3-ASR-1.7B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit) | 1.7B | Speech recognition (8-bit quantized) |
| [mlx-community/Qwen3-ForcedAligner-0.6B-8bit](https://huggingface.co/mlx-community/Qwen3-ForcedAligner-0.6B-8bit) | 0.6B | Word-level alignment (8-bit quantized) |

**Supported Languages:** Chinese, Cantonese, English, German, Spanish, French, Italian, Portuguese, Russian, Korean, Japanese

## CLI Usage

### Speech Recognition (ASR)

```bash
# Basic transcription
uv run mlx_audio.stt.generate --model mlx-community/Qwen3-ASR-0.6B-8bit --audio audio.wav --output-path output

# With language specification
uv run mlx_audio.stt.generate --model mlx-community/Qwen3-ASR-1.7B-8bit --audio audio.wav --output-path output --language English

# Streaming output
uv run mlx_audio.stt.generate --model mlx-community/Qwen3-ASR-0.6B-8bit --audio audio.wav --output-path output --stream
```

### Forced Alignment

```bash
# Word-level alignment (requires text input)
uv run mlx_audio.stt.generate --model mlx-community/Qwen3-ForcedAligner-0.6B-8bit \
    --audio audio.wav \
    --text "The transcript to align" \
    --language English
```

## Python Usage

### Speech Recognition

```python
from mlx_audio.stt import load

# Load model
model = load("mlx-community/Qwen3-ASR-0.6B-8bit")

# Transcribe audio
result = model.generate("audio.wav", language="English")
print(result.text)

# With timing info
for segment in result.segments:
    print(f"[{segment['start']:.2f}s - {segment['end']:.2f}s] {segment['text']}")
```

### Token log probabilities

To inspect a transcription, request the log probability of each selected token.
For example, place an English recording at `audio.wav` and run the following.

```python
from mlx_audio.stt import load

model = load("mlx-community/Qwen3-ASR-0.6B-4bit")
result = model.generate("audio.wav", language="English", return_logprobs=True)
for segment in result.segments:
    print(segment["text"], segment["avg_logprob"], segment["min_logprob"])
    for token, score in zip(segment["token_ids"], segment["token_logprobs"]):
        print(token, score)
```

Each score is a natural log probability after logits processing and before
sampling. When the sequential decoder returns half-precision scores, the
report normalizes them in float32 on Metal or float64 on CPU. This does not
change which tokens are chosen.
A segment with no generated tokens has empty lists and `None` for
both summaries. Token IDs exclude the end token and include the language
prefix when the model detects the language automatically. The displayed text
omits that prefix. For streaming access to the full distribution, use
`model.stream_generate()`.

To save the same scores in `output.json`, pass the option through the CLI.

```bash
python -m mlx_audio.stt.generate --model mlx-community/Qwen3-ASR-0.6B-4bit \
    --audio audio.wav --language English --output-path output --format json \
    --gen-kwargs '{"return_logprobs": true}'
```

### Multiple-input Transcription

```python
from mlx_audio.stt import load

model = load("mlx-community/Qwen3-ASR-0.6B-8bit")

results = model.generate(
    ["audio1.wav", "audio2.wav"],
    language=["English", "French"],
)

for result in results:
    print(result.text)
```

Inputs are processed independently and serially. ``batch_size`` only batches
chunks within one input. A single language applies to all inputs; a list with one
language per input sets them individually. Streaming accepts only one audio input
at a time.

### Streaming Transcription

```python
from mlx_audio.stt import load

model = load("mlx-community/Qwen3-ASR-0.6B-8bit")

# Text deltas do not have timestamps. Empty-text events carry coarse audio
# chunk extents; use the forced aligner below for text-level timestamps.
for event in model.stream_transcribe("audio.wav", language="English"):
    if event.text:
        print(event.text, end="", flush=True)
    elif event.start_time is not None:
        print(f"\nchunk: {event.start_time:.2f}s - {event.end_time:.2f}s")
```

### Forced Alignment

```python
from mlx_audio.stt import load

# Load forced aligner
model = load("mlx-community/Qwen3-ForcedAligner-0.6B-8bit")

# Align text to audio (model.align is also available as an alias)
result = model.generate(
    audio="audio.wav",
    text="I have a dream that one day",
    language="English"
)

# Print word-level timestamps
for item in result:
    print(f"[{item.start_time:.2f}s - {item.end_time:.2f}s] {item.text}")
```

### Batch Alignment

```python
from mlx_audio.stt import load

model = load("mlx-community/Qwen3-ForcedAligner-0.6B-8bit")

# Align multiple audio-text pairs
results = model.generate(
    audio=["audio1.wav", "audio2.wav"],
    text=["First transcript", "Second transcript"],
    language="English"
)

for i, result in enumerate(results):
    print(f"\nSample {i + 1}:")
    for item in result:
        print(f"  [{item.start_time:.2f}s - {item.end_time:.2f}s] {item.text}")
```

### Check Supported Languages

```python
from mlx_audio.stt import load

model = load("mlx-community/Qwen3-ASR-0.6B-8bit")
print(model.get_supported_languages())
# ['cantonese', 'chinese', 'english', 'french', 'german', 'italian',
#  'japanese', 'korean', 'portuguese', 'russian', 'spanish']
```

## Output Format

### ASR Output

```python
STTOutput(
    text="Full transcription text",
    segments=[
        {"text": "segment text", "start": 0.0, "end": 2.5},
        ...
    ],
    prompt_tokens=1234,
    generation_tokens=56,
    total_tokens=1290,
    total_time=3.2,
    prompt_tps=385.6,
    generation_tps=17.5
)
```

### Forced Alignment Output

```python
ForcedAlignResult(
    items=[
        ForcedAlignItem(text="word", start_time=0.12, end_time=0.45),
        ...
    ]
)
```
