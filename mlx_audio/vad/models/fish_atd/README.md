# Fish Audio Realtime1-Mini-ATD

[Realtime1-Mini-ATD](https://huggingface.co/fishaudio/realtime1-mini-atd)
detects turn changes from user speech and a flag indicating whether the assistant
is playing audio. The original BF16 weights load directly (about 9.7 GB).

```python
from mlx_audio.vad import load

model = load("fishaudio/realtime1-mini-atd", strict=True)
for result in model.generate("conversation.wav"):
    print(result.t_end_s, result.decoded_token, result.probs)
```

The offline generator emits one result per complete chunk. Pass `playing=True`
during assistant playback or supply a function of the zero-based chunk index,
such as `playing=lambda k: 2 <= k * 0.32 < 5`.

## Live input

Create one independent session per caller. Use raw mono 16 kHz float32 PCM
without peak normalization. Read 5,360 samples initially, then 5,120 new samples
per step. The initial 240 extra samples complete the last STFT frame. The
session retains that overlap and runs four chunks of silence before the first
prediction by default. Set `preroll_chunks=0` to disable preroll.

```python
from mlx_audio.utils import load_audio

pcm = load_audio("conversation.wav", sample_rate=16000)
session = model.create_streaming_session()
offset = 0
while offset + session.samples_needed <= len(pcm):
    end = offset + session.samples_needed
    result = session.step(pcm[offset:end], playing=False)
    offset = end
    if result.decoded_token == "<|user_turn_end|>":
        print("Turn ended at", result.t_end_s)
```

Use `decoded_token` for decisions. The session pools event probabilities over
two chunks, suppresses repeats and confirms turn endings. `raw_token`,
`aggregated_token`, `probs` and `logits` expose the intermediate outputs.
`session.reset()` starts a fresh stream. Automatic quiet and hard context
resets preserve the audio clock and appear in `reset_reason`.

| Event | Suggested action |
|---|---|
| `<\|user_turn_taken\|>` | Stop any assistant playback and listen. |
| `<\|user_backchannel\|>` | Keep playing if the assistant is speaking. |
| `<\|user_turn_end_eager\|>` | Prepare a draft and hold playback. |
| `<\|user_turn_resumed\|>` | Discard the draft and continue listening. |
| `<\|user_turn_end\|>` | Close the input to [Thinker](../../../stt/models/fish_omni/README.md) or another responder. |

The remaining labels distinguish user speech, silence and third-party audio.
The weights use the [Fish Audio Community License v1.1](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/main/LICENSE).
The MLX encoder and streaming logic are adapted from Fish Audio's
[Apache-2.0 inference code](https://huggingface.co/fishaudio/realtime1-mini-atd/tree/main).
See the [upstream notice](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/main/NOTICE).
