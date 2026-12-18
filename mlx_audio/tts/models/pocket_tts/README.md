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

The 4.5M, 6.8M and 13.3M pipelines share weights across a static batch on
Metal. Each row has its own prompt position, random samples, stopping point
and decoder history. Similar-length prompts use the GPU more efficiently.
The first batch waits for pending weight preparation and compiles its own
programs on demand. A list of one uses `generate`. Unsupported devices,
checkpoints, prompt sizes or sampling options use sequential generation.
A fixed seed reproduces a fixed batch. The noise draws differ from separate
calls to `generate`.

### Command line

```bash
python -m mlx_audio.tts.generate \
  --model gradium/phonon-4.5m-en-9voices \
  --voice Harper \
  --text "Hello, this is Phonon running on Apple Silicon." \
  --play
```

Add `--stream` to the CLI command for streaming playback, or pass `stream=True`
to `model.generate()` to receive audio chunks in Python.

### Streaming behavior

The Python and CLI paths share the same grouped MLX implementation. The
first 80 ms frame runs separately. Later groups advance up to 28 dependent
flow steps and pass their latents to Mimi in one call. The streaming interval
controls the packet size. Packets can arrive in bursts, so buffer them for
playback. The first call can take longer while MLX traces the graph.

On Apple silicon the 4.5M, 6.8M and 13.3M English checkpoints automatically
warm up a dedicated worker per model. It uses scratch buffers and a private
random key to prepare both decoder packet sizes. Short and medium sentences
share a 512-position cache shape so they can reuse the prepared traces.

For interactive use, load the model before speech is needed and reuse
that instance across requests. Eager loading waits up to 60 ms for the
worker. If the worker is ready, the loader also primes a local Metal stream.
The loader tokenizes a synthetic prompt, runs the embedding lookup and
prefill, then runs up to five decoder groups on scratch state. It checks a
40 ms budget after each group, so a group in progress can finish beyond that
budget. This work counts toward model loading. It uses no caller text,
reference audio or public random draws. Requests on the loading thread skip worker handoffs.
Other threads use the prepared worker.

A lazy load defers preparation until the first eligible request and skips
the wait. While compilation is running, grouped MLX serves the request
without tracing a second 28-step graph. The next eligible request after
warmup switches automatically. A shader cache miss can still increase
first-request latency.

The accelerated decoder traces four flow steps at a time and reuses that
trace seven times per group. It queues the first four predictions immediately,
then eight at a time while MLX builds the rest. All predictions stay on the
same path for the entire request. If setup or compilation fails, grouped
MLX stays available. Errors during accelerated generation propagate to the
caller without replaying audio.

The 4.5M model prepares the nine built-in voice embeddings once and adds
the selected embedding to each prediction. The
6.8M and 13.3M models can prepare the checkpoint’s `default-voice.safetensors`
during eager loading. The accelerated path reuses its speaker keys and values
across requests until the file changes or the model reloads. Other voices
are prepared per request. Each sentence attends to the speaker prefix and
its own text. These models
predict the latent directly, without the 4.5M timestep embeddings or final
noise addition. Speaker prompts over 1,024 positions use grouped MLX.

The prompt uses the MLX transformer projections and attention. A Metal
kernel rotates the queries and keys and writes the decoder cache directly.
Prompt processing ends at the last key and value projection. On the loading
thread, dense prompts share compiled MLX operations in two length ranges,
9–32 and 33–64 tokens. Keeping these ranges separate preserves FP32 rounding.
Causal attention hides right padding. The first prediction writes at the
actual prompt length. Packed projections, other prompt lengths and changes
in speaker prefix length or cache capacity use the exact prompt shape.
No user text or generated audio is cached.

Flow and Mimi use `mx.fast.metal_kernel` for their projections. Mimi unpacks pairs
of codes, reuses scales across each quantization group and applies activation
or residual operations in the same kernel. Mimi computes windowed attention
in threadgroup memory. Each convolution writes the next layer’s left context
directly into its output buffer. The decoder can run one group
ahead while the caller delivers packets. Other architectures, custom cache states,
multiple flow steps and clamped noise retain the general grouped implementation.

The optimized projections accept dense FP32, FP16 and BF16 weights and the
following MLX weight formats, including per-layer combinations. The runtime
keeps a second packed copy of projection weights alongside their metadata
for the kernels. The 6.8M and 13.3M transformer projections read BF16
weights directly when available. The dot products accumulate in FP32.

| Format | Bits | Group sizes |
|---|---|---|
| Affine | 1, 2, 3, 4, 5, 6, 8 | 32, 64, 128 |
| MXFP4 | 4 | 32 |
| MXFP8 | 8 | 32 |
| NVFP4 | 4 | 16 |

Quantization can change pronunciation and the end-of-speech decision. Check
the actual speech and duration before using an aggressively quantized model.
The 4.5M model is particularly sensitive to low-bit flow transformer weights.

The sampler advances the public random stream for the predictions consumed
by each sentence, including its stop frame. Floating-point differences in
attention and batched convolution can still change the waveform for a fixed
seed between the grouped and accelerated paths.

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
