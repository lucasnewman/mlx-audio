# Phonon

[Gradium's Phonon models](https://huggingface.co/collections/gradium/phonon) generate 24 kHz speech on Apple Silicon and support streaming audio generation.

## Supported Models

| Model | Parameters | Languages |
|---|---|---|
| [gradium/phonon-4.5m-en-9voices](https://huggingface.co/gradium/phonon-4.5m-en-9voices) | 4.5M | English, nine built-in voices |
| [gradium/phonon-6.8m-en](https://huggingface.co/gradium/phonon-6.8m-en) | 6.8M | English |
| [gradium/phonon-13.3m-en](https://huggingface.co/gradium/phonon-13.3m-en) | 13.3M | English |
| [gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en) | 31M | English |
| [gradium/phonon-40m-en](https://huggingface.co/gradium/phonon-40m-en) | 40M | English |
| [gradium/phonon-40m-fr](https://huggingface.co/gradium/phonon-40m-fr) | 40M | French |
| [gradium/phonon-40m-de](https://huggingface.co/gradium/phonon-40m-de) | 40M | German |
| [gradium/phonon-40m-es](https://huggingface.co/gradium/phonon-40m-es) | 40M | Spanish |
| [gradium/phonon-40m-pt](https://huggingface.co/gradium/phonon-40m-pt) | 40M | Portuguese |
| [gradium/phonon-40m-ar](https://huggingface.co/gradium/phonon-40m-ar) | 40M | Arabic |
| [gradium/phonon-40m-nl](https://huggingface.co/gradium/phonon-40m-nl) | 40M | Dutch |
| [gradium/phonon-40m-fi](https://huggingface.co/gradium/phonon-40m-fi) | 40M | Finnish |
| [gradium/phonon-40m-hi](https://huggingface.co/gradium/phonon-40m-hi) | 40M | Hindi |
| [gradium/phonon-40m-it](https://huggingface.co/gradium/phonon-40m-it) | 40M | Italian |
| [gradium/phonon-40m-ja](https://huggingface.co/gradium/phonon-40m-ja) | 40M | Japanese |
| [gradium/phonon-40m-ko](https://huggingface.co/gradium/phonon-40m-ko) | 40M | Korean |
| [gradium/phonon-40m-no](https://huggingface.co/gradium/phonon-40m-no) | 40M | Norwegian |
| [gradium/phonon-40m-pl](https://huggingface.co/gradium/phonon-40m-pl) | 40M | Polish |
| [gradium/phonon-40m-sv](https://huggingface.co/gradium/phonon-40m-sv) | 40M | Swedish |
| [gradium/phonon-40m-multilingual](https://huggingface.co/gradium/phonon-40m-multilingual) | 40M | English, French, German, Spanish, Portuguese |

## Usage

### Python

```python
import numpy as np

from mlx_audio.audio_io import write
from mlx_audio.tts.utils import load

model = load("gradium/phonon-6.8m-en")

result = next(model.generate(
    text="Hello, this is Phonon running on Apple Silicon.",
))
write("phonon.wav", np.array(result.audio), result.sample_rate)
```

### Eager or lazy loading

For a voice assistant or a server, use the default **eager loading**.
Load the model once at startup and reuse it across requests. On Apple
silicon, the 4.5M, 6.8M and 13.3M English models start warming up during
loading so you wait less for speech when a request arrives.

Use **lazy loading** if speech is optional and you want a faster startup.
Calling `load("gradium/phonon-6.8m-en", lazy=True)` defers warmup until
the first request, so that request can take longer.

### Multiple prompts

Pass a list of independent prompts to `batch_generate`. Each result carries
the input index in `sequence_idx`. For the 4.5M model you can also pass a
matching list of built-in voice names in `voices`. Use a single `temperature`
for all inputs or pass one finite, nonnegative value per prompt. For example,
`temperature=[0.0, 0.8]` uses deterministic sampling for the first prompt and
the default Phonon temperature for the second.

```python
texts = ["The train leaves at noon.", "Please remember to bring your umbrella."]
for item in model.batch_generate(texts):
    write(f"speech-{item.sequence_idx}.wav", np.asarray(item.audio), item.sample_rate)
```

With `stream=True, streaming_interval=0.08`, route each 80 ms packet by
`sequence_idx`. Each input gets its own `is_final_chunk` marker, which can
have an empty audio buffer. With streaming disabled, the call yields one
complete waveform per input in input order.

For best throughput, batch prompts of similar length. The 4.5M, 6.8M and
13.3M English models can process them together on Apple silicon. The first
batch can take longer. Unsupported configurations process prompts one at a
time. A fixed seed reproduces the same batch, but generating each prompt
separately can produce different audio.

### Command line

```bash
python -m mlx_audio.tts.generate \
  --model gradium/phonon-4.5m-en-9voices \
  --voice Harper \
  --text "Hello, this is Phonon running on Apple Silicon." \
  --play
```

### Streaming

Add `--stream` to the CLI command to start playback before the full clip
is ready. In Python, set `stream=True` and use `streaming_interval` to
choose how many seconds of audio to receive at a time. For example,
`streaming_interval=0.08` gives you 80 ms chunks. Buffer the chunks for
smooth playback because several can arrive together.

You can start generating speech while the model warms up. Subsequent
requests use acceleration automatically once it’s ready. Even with the
same seed, the audio can differ slightly before and after warmup.

### Quantization

The 4.5M, 6.8M and 13.3M English models support FP32, FP16, BF16 and the
following MLX formats. You can mix formats across layers. Allow extra
memory for a second copy of the projection weights when using acceleration.

| Format | Bits | Group sizes |
|---|---|---|
| Affine | 1, 2, 3, 4, 5, 6, 8 | 32, 64, 128 |
| MXFP4 | 4 | 32 |
| MXFP8 | 8 | 32 |
| NVFP4 | 4 | 16 |

Quantization can change pronunciation and the end-of-speech decision. Check
the actual speech and duration before using an aggressively quantized model.
The 4.5M model is particularly sensitive to low-bit flow transformer weights.

## Voices

Omit `voice` or pass `"default"` for the checkpoint's default voice.

**4.5M** speaks only its nine built-in voices. Choose Tilly (default), Reuben,
Sterling, Russell, Toby, Harper, Marlowe, Brooklyn or Freya with
`model.generate(text="Hello there.", voice="Harper")` or `--voice Harper`.
Names are case-insensitive. The [model card](https://huggingface.co/gradium/phonon-4.5m-en-9voices#voices)
also lists the accepted `voice_name` IDs.

For very short English prompts such as `Hello!` or `Come in`, the built-in
voices can drop the first sound. MLX-Audio adds quotation marks around the
first word during tokenization when a plain one- or two-word chunk uses
fewer than four tokens. This can improve pronunciation, though some
voices still struggle with short prompts.

**6.8M, 13M, 31M and 40M** accept a Phonon voice embedding from the
[Gradium catalog](https://huggingface.co/gradium/phonon-voices) or a custom
embedding exported from Gradium Studio. Pass the local `.safetensors` path
or an `hf://` URL as `voice`. For example, to use Easton's voice in Python,
pass `voice="hf://gradium/phonon-voices/voices/LMDIYE0Oa377Qh6Z.safetensors"`.

## Reference

[Gradium's Phonon runtime](https://github.com/gradium-ai/xn-ptts) is available
under [MIT](https://github.com/gradium-ai/xn-ptts/blob/main/LICENSE-MIT) or
[Apache 2.0](https://github.com/gradium-ai/xn-ptts/blob/main/LICENSE-APACHE).
