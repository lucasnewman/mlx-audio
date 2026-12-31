# Fish Audio Realtime1-Mini-Thinker

[Realtime1-Mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker)
listens to speech and generates text or a tool call. The official BF16 checkpoint
loads directly and takes about 72 GB to download. Use a separate TTS model to
speak the reply.

## Live conversation with S2 Pro

Use headphones to keep the speaker output out of the microphone. Wait for
`Listening` before speaking. Press Ctrl-C to end the session.

```bash
python -m mlx_audio.sts.live --model fishaudio/realtime1-mini-thinker --thinker-bits 8
```

The live path loads [ATD](../../../vad/models/fish_atd/README.md) and
[S2 Pro](https://huggingface.co/mlx-community/fish-audio-s2-pro) automatically.
All three checkpoints stay resident. `--thinker-bits 8` quantizes Thinker in
memory at startup, leaving the downloaded files intact. The 8-bit run used
about 61 GB of MLX memory. Omitting the flag loads the original weights and
used about 93 GB. Leave additional room for macOS and other applications.
You can also supply local MLX conversions of the same models without the flag.
A local Thinker directory should contain a `config.json` with `model_type`
set to `fish_omni`.

For a consistent voice, supply a clean recording and its matching transcript.
S2 Pro encodes the clip once per session. Without a reference the synthesized
voice can vary between phrases.

```bash
python -m mlx_audio.sts.live \
    --model fishaudio/realtime1-mini-thinker \
    --thinker-bits 8 \
    --vad-model fishaudio/realtime1-mini-atd \
    --tts-model mlx-community/fish-audio-s2-pro \
    --ref-audio voice.wav --ref-text "This is my reference recording." \
    --system-prompt "Give short spoken answers." --seed 4
```

* Use `--list-devices`, `--input-device` and `--output-device` to select a
  16 kHz mono microphone and 44.1 kHz speaker output. There is no echo cancellation.
* ATD listens in 320 ms steps, including during playback. A tentative ending
  starts a private draft. Resuming speech discards that draft. Only confirmed
  replies play. Use `--no-eager` to disable speculative work.
* Taking the floor cancels the reply and clears queued audio. Brief listener
  acknowledgements can leave playback running. Audio already submitted to the
  output device may still play. The next turn retains the previous user audio
  in Thinker's cache and only fully played assistant phrases. A cut-off phrase
  is omitted.
* Fish uses a 0.45 second playback buffer. Set `--playback-buffer` between 0
  and 0.5 seconds to trade startup latency for protection against underruns.
  `--max-frames` limits input packets and drains a confirmed reply before exit.
* Thinker uses greedy decoding without thinking by default. `--temperature`,
  `--top-p`, `--top-k` and `--max-tokens` control Thinker. The default system
  prompt asks for concise spoken answers. Pass `--system-prompt ""` to omit it.

To reproduce the five-turn replay on macOS with the checkpoints cached, run
`HF_HUB_OFFLINE=1 FISH_LIVE_TEST=1 python -m pytest -q tests/sts/test_fish_live_weights.py`.
It uses `say` to render synthetic speech and virtual callbacks to capture the
output. It checks recall before and after interrupting a story with a new
question.

## Answer a recording

```python
from mlx_audio.stt import load

model = load("fishaudio/realtime1-mini-thinker", strict=True)
print(model.generate("question.wav").text)

for part in model.generate(
    "meeting.wav", prompt="Summarize the decisions in one sentence.", stream=True
):
    print(part.text, end="", flush=True)
```

```bash
python -m mlx_audio.stt.generate \
    --model fishaudio/realtime1-mini-thinker --audio question.wav \
    --prompt "Transcribe the speech verbatim." --output-path -
```

Omit `prompt` to let the model answer the spoken question. Pass `system_prompt`,
prior text messages in `history`, or function schemas in `tools` to use the
checkpoint's chat template. Tool calls are returned as text. Your application
decides whether to execute them.

Generation defaults to greedy decoding. Set `temperature=0.6` to sample with
`top_p=0.9` and `top_k=30`. With thinking enabled, `max_tokens` includes the
thinking budget and only the reply is returned. Set `enable_thinking=False`
for a shorter response latency. This port uses autoregressive decoding and
skips the optional speculative MTP head.

## Stream a user turn

Feed mono 16 kHz float32 PCM in arbitrary packets. Each `step()` processes
available one-second blocks, preserving the audio and language caches. Call
`close()` at the end of the utterance to process the remaining samples and
start the reply. Create a session for each new turn.

```python
import numpy as np
from mlx_audio.utils import load_audio

pcm = np.asarray(load_audio("question.wav", sample_rate=16000))
session = model.create_streaming_session(enable_thinking=False)
for start in range(0, len(pcm), 1600):
    session.feed(pcm[start:start + 1600])
    session.step()

session.close()
while not session.done:
    for delta in session.step(max_decode_tokens=4):
        print(delta, end="", flush=True)
```

## Let ATD end the turn

This example keeps both BF16 models in memory and feeds them the same
microphone packets. It waits for a confirmed turn ending, so a pause followed
by more speech stays in the same request. For a file, leave trailing silence
for [ATD](../../../vad/models/fish_atd/README.md) to confirm the ending.

```python
from mlx_audio.vad import load as load_vad

detector = load_vad("fishaudio/realtime1-mini-atd").create_streaming_session()
session = model.create_streaming_session(enable_thinking=False)
offset = 0
while offset + detector.samples_needed <= len(pcm):
    end = offset + detector.samples_needed
    packet = pcm[offset:end]
    event = detector.step(packet, playing=False)
    session.feed(packet)
    session.step()
    offset = end
    if event.decoded_token == "<|user_turn_end|>":
        break
else:
    session.feed(pcm[offset:])

session.close()
while not session.done:
    for delta in session.step():
        print(delta, end="", flush=True)
```

The audio frontend uses the non-centered STFT and padding in Thinker's config,
with the fixed log-mel calibration from ATD.

The weights use the [Fish Audio Community License v1.1](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/main/LICENSE).
The shared encoder is adapted from Fish Audio's [Apache-2.0 reference implementation](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/main/audio_encoder_fish_atd.py).
