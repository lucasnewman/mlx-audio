# Caramel-2

[Caramel-2](https://huggingface.co/naklecha/caramel-2) is a 1.1B English text-to-speech model from [Cloudy](https://cloudy.so). MLX Audio loads the original checkpoint directly. It produces mono audio at 48 kHz using two preset voices, without a reference recording.

## Command line

```bash
python -m mlx_audio.tts.generate \
    --model naklecha/caramel-2 \
    --text "One moment.<p:500> Let's begin." \
    --voice caramel-2-female \
    --instruct thinking
```

Use `<p:200>`, `<p:500>` or `<p:900>` to request a pause in milliseconds. The tone options for `--instruct` (Python: `style`) are `normal`, `thinking`, `happy`, `excited`, `serious` and `shout`.

## Python

```python
from mlx_audio.tts.utils import load

model = load("naklecha/caramel-2")
result, = model.generate(text="The blue door is open.")
audio = result.audio

for chunk in model.generate(
    text="Wait.<p:200> Go.", voice="caramel-2-male", stream=True
):
    print(chunk.samples, chunk.sample_rate, chunk.is_final_chunk)
```

The default voice is `caramel-2-female`. Offline generation ranks four takes with 16 flow steps each and returns the selected waveform. Set `best_of=1` to skip ranking. Streaming uses one take with seven steps and emits 320 ms chunks, with a shorter final chunk when needed. To compare the two modes use the same voice, `seed`, `steps` and `best_of=1`.

Both modes return the raw 48 kHz mono waveform. The publisher's standalone script applies a mastering chain when exporting its offline WAV. MLX Audio leaves that step to the caller.

The Python `max_tokens` argument limits acoustic patches (160 ms each), not text tokens. Each result's `token_count` counts the patches in that result. Only the first chunk reports the prompt tokens.
