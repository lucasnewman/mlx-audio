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

`event["delegations"]` contains completed requests as dictionaries with a
`content` field. The model keeps task text out of the audio and never runs
external actions. Applications can validate requests and send results with
`call.step(chunk, prefix=feedback)`. Set `system_prompt="para"` for the
checkpoint's expressive speech preset, `"gui"` for delegation, or supply a
custom prompt. Some GUI turns contain only a delegation.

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
