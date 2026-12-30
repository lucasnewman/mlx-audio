# TinyASR

[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
provides 38 quantized speech recognition packs. MLX-Audio downloads just the
selected `.tzf.gz` file, typically 30–38 MiB. The pack contains the Zipformer
or Zapformer encoder, transducer decoder, and vocabulary. Inference runs in
MLX with the original INT4 and INT8 codes for compatible linear layers and
embeddings.

## Transcribe a recording

```python
from mlx_audio.stt import load

model = load("TelegramMessenger/TinyASR", language="en")
result = model.generate("examples/voice_prompts/en_man.wav")
print(result.text)
for segment in result.segments:
    for word in segment["words"]:
        print(word["start"], word["end"], word["word"])
```

```bash
python -m mlx_audio.stt.generate \
  --model TelegramMessenger/TinyASR \
  --language en \
  --audio examples/voice_prompts/en_man.wav \
  --output-path -
```

File inputs are resampled to mono at 16 kHz. For array input, supply a 1-D
16 kHz floating-point waveform. Full-context decoding uses `beam_size=4`.
Set `beam_size=1` for greedy decoding, or pass `--gen-kwargs '{"beam_size": 1}'`
on the CLI. Long recordings are split near quiet points in windows of up to
`chunk_duration` seconds (default 30). Word times are estimates from token
emissions at 40 ms intervals. Languages written without spaces can have
several characters per timed unit.

## Select a pack

The default pack is `en-ru-uk` with English selected. Pass a language at load
time to select a different pack. Each transcription uses one language.
The repository ID also allows switching packs at generation time. To keep
inference limited to one pack, specify `pack` or open a local file.

```python
model = load("TelegramMessenger/TinyASR", language="es")
print(model.config.languages)  # ['en', 'es', 'it', 'pt']
print(model.generate("italian.wav", language="it").text)

model = load("TelegramMessenger/TinyASR", language="zh-Hant")
model = load("TelegramMessenger/TinyASR", pack="en-fa", language="fa")
model = load("models/ja.tzf.gz", language="ja-Hira")
```

[Available packs](https://huggingface.co/TelegramMessenger/TinyASR/tree/main/models)
include script and regional variants. Use `model.config.languages` to see the
exact tags. Local `.tzf` and `.tzf.gz` files default to the first language in
the pack. For subtitles, use `--format srt` or `--format vtt` with a recording.

## Stream audio

For a file, `model.generate("audio.wav", stream=True)` yields text deltas.
For live input, create a session per utterance and feed mono float32 PCM
at 16 kHz.

```python
from mlx_audio.stt.utils import load_audio

model = load("TelegramMessenger/TinyASR", language="en")
session = model.create_streaming_session()
pcm = load_audio("examples/voice_prompts/en_man.wav")
for start in range(0, len(pcm), 1600):
    session.feed(pcm[start:start + 1600])
    print("".join(session.step()), end="", flush=True)
session.close()
while not session.done:
    print("".join(session.step()), end="", flush=True)
```

Streaming uses TinyASR's greedy first pass. Deltas are append-only and may
omit words or punctuation that full-context decoding recovers. For a final
transcript, run `generate` on the complete recording. The separate TinyLID,
Silero VAD, end-of-utterance classifier, and TinyPar paragraph splitter
are outside this ASR implementation.

## Attribution

The [model packs and training code](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/LICENSE)
and [dkaraush/tinyasr reference implementation](https://github.com/dkaraush/tinyasr/blob/main/LICENSE)
are licensed under Apache 2.0. The MLX implementation follows the reference
[Zipformer transducer](https://github.com/dkaraush/tinyasr/blob/main/src/model.rs)
and [Zapformer encoder](https://github.com/dkaraush/tinyasr/blob/main/src/zapformer.rs).
