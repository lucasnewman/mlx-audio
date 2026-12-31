# LLaDA3.0-Live

[inclusionAI/LLaDA3.0-Live](https://huggingface.co/inclusionAI/LLaDA3.0-Live)
supports English and Chinese speech dialogue and text-to-speech. The MLX
loader reads the original Thinker, Talker and token router directly. The
paired weights total about 22 GB. Inference runs locally without executing
the checkpoint's Python files.

## Talk through a microphone

Use headphones to prevent the microphone from picking up the assistant.
Keep speaking during playback to interrupt. Press Ctrl-C to end the call.

```bash
python -m mlx_audio.sts.live --model inclusionAI/LLaDA3.0-Live
```

The Thinker can keep listening indefinitely if it hears room noise between
words. The live CLI adapts the [upstream microphone gate](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/web/audio_input.py)
to raw microphone levels. It starts at −40 dBFS, adjusts to steady background
noise and keeps one 400 ms chunk after speech to preserve word endings. It
sends digital silence for quiet chunks so the conversation clock keeps running.
Direct calls to `step()` and recorded-file generation use the supplied audio unchanged.

### Troubleshoot microphone input

Add `--debug` to show the opened devices and one line per 400 ms on stderr.
Use `python -m mlx_audio.sts.live --list-devices` to find another microphone,
then select it with `--input-device INDEX`.

- `mic_rms` measures the raw microphone. If it stays at `-inf` during speech,
  check the device, mute and microphone permission.
- `16k_rms` measures what reaches the Thinker. Expect `gated=False` during speech
  and `gated=True` with `16k_rms=-inf` during pauses. If quiet speech gets
  gated, try a lower fixed threshold like `--silence-threshold-db -45`. If
  room noise keeps getting through, try `--silence-threshold-db -35`.
  Use `--no-silence-gate` to compare with raw input.
- `state=listen` can also occur in silence. A growing `cache` means the Thinker
  is processing chunks. Watch for `state=response` and `text_tokens` after you pause.
- `delegation=` shows the complete background request once its closing tag arrives.
  A request can span several chunks with `text_tokens=0`. Debug logs can contain
  sensitive request details.
- `output` shows the duration and level of synthesized audio before silence
  padding. If there is output but you hear nothing, check `--output-device`.
  Repeated `step` times above 400 ms mean inference is falling behind capture.

## Answer a recorded question

```bash
python -m mlx_audio.sts.generate --model inclusionAI/LLaDA3.0-Live \
    --audio question.wav --output-path answer.wav
```

The command saves the first spoken reply to `answer.wav` and its text to
`answer.txt`. Pass `--gen-kwargs '{"language":"en","mode":"self_spec"}'`
to select the English voice conditioning and greedy self-speculative decoding.
The defaults are automatic language detection and greedy autoregressive decoding.

```python
from mlx_audio import audio_io
from mlx_audio.sts.utils import load_model

model = load_model("inclusionAI/LLaDA3.0-Live")
reply = model.generate("question.wav")
print(reply.text)
audio_io.write("answer.wav", reply.audio, reply.sample_rate)
```

For mono arrays, pass the input rate with `sample_rate=` (default 16000).
`tail_chunks` allows extra 400 ms intervals of silence after the input for the
Thinker to finish its response. Set `text_only=True` to skip speech synthesis.
The text is the assistant's answer. To load only the Thinker, use the local
`thinker/` directory of a downloaded snapshot.

## Stream a conversation in Python

Create a separate session for each call. Supply exactly 6,400 mono samples at
16 kHz per step, including silence and microphone audio during playback.
A step returns a dictionary with the conversation state, text, style tags,
delegation events and up to five 80 ms frames of 24 kHz mono audio.

```python
def converse(model, microphone_chunks, play):
    with model.new_duplex_session(language="en") as call:
        for chunk in microphone_chunks:
            event = call.step(chunk)
            if event["protocol_errors"]:
                raise ValueError(event["protocol_errors"])
            print(event["text"], end="", flush=True)
            if event["audio"] is not None:
                play(event["audio"], model.sample_rate)
```

Queue playback without blocking microphone capture. A `listen` decision
cancels pending synthesis. Continue sending audio after `turn_eos` while the
Talker finishes speaking. For offline playback, `call.read_audio()` drains
the remaining speech after the text turn ends.

## Handle background requests

The default prompt lets the model acknowledge a request aloud and then
delegate it in natural language. The `gui` preset can delegate without
speaking. The `para` preset is for expressive speech. Each completed request
appears in `event["delegations"]` as a dictionary with a `content` field.
Without a callback, no task runs.

Pass a regular or async Python function as `on_delegation` to `run_live` or
`model.new_duplex_session`. The function receives the request string. Return a
short text result for the model to speak about, or `None` to skip feedback.
From the repository root, try the [mock flight lookup](../../../../examples/llada3_live_delegation.py)
and ask for the fastest flight from San Francisco to New York.

```bash
python -m mlx_audio.sts.live --model inclusionAI/LLaDA3.0-Live \
    --debug --on-delegation examples.llada3_live_delegation:handle
```

The CLI imports the named Python function. Use a trusted module. The same
callback works directly in Python.

```python
from examples.llada3_live_delegation import handle
from mlx_audio.sts.live import run_live

run_live("inclusionAI/LLaDA3.0-Live", on_delegation=handle, debug=True)
```

Each session runs callbacks in order on a background thread. Keep supplying
audio during the lookup. The session wraps each result as a `task_event`
and adds it to a later audio chunk after the current reply finishes.
`delegation_feedback=True` marks that chunk in debug logs. If a callback
raises, the model gets a failure event without exception details. Closing
the session discards pending requests and ignores late results. An in-flight
callback may still finish, so set timeouts on external services.

Validate model-generated requests before acting on them, especially dates,
names and numbers. If your application handles `event["delegations"]` itself,
omit the callback and use `call.step(chunk, prefix=feedback)` to send feedback.

## Synthesize text

```bash
python -m mlx_audio.sts.generate --model inclusionAI/LLaDA3.0-Live \
    --subfolder talker --text "Hello, how are you?" --output-path hello.wav
```

```python
speech = model.generate(text="你好，很高兴认识你。", language="zh", instruct="喜悦")
audio_io.write("hello.wav", speech.audio, speech.sample_rate)

for frame in model.stream_audio("Welcome back!", language="en", seed=43):
    assert frame.shape == (1920,)
```

The checkpoint supplies one voice, `llada_female`. Use `instruct` for
delivery, such as `语速慢` for slower speech. `temperature`, `top_k`,
`top_p`, `seed` and `max_talker_steps` control synthesis. English number
expansion applies to complete utterances. For streaming text that spans
multiple chunks, spell numbers out when pronunciation matters.

## Attribution

The [model](https://huggingface.co/inclusionAI/LLaDA3.0-Live) and
[reference implementation](https://github.com/inclusionAI/LLaDA3.0-Live)
are from Inclusion AI, Ant Group, under
[Apache 2.0](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/LICENSE).
The MLX implementation reuses mlx-audio's Bailing MoE V3 backbone,
Qwen3-ASR encoder blocks, Qwen3 transformer and Qwen3-TTS waveform decoder.
