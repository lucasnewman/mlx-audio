# Caramel-2

[Caramel-2](https://huggingface.co/naklecha/caramel-2) is a 1.1B-parameter
English text-to-speech model from [Cloudy](https://cloudy.so). MLX Audio loads
the original checkpoint directly and generates 48 kHz mono audio using one of
two preset voices.

## Command line

```bash
python -m mlx_audio.tts.generate \
  --model naklecha/caramel-2 \
  --text "One moment.<p:500> Let's begin." \
  --voice caramel-2-female \
  --instruct thinking
```

Use `<p:200>`, `<p:500>`, or `<p:900>` to suggest a pause in milliseconds.
Set the tone with `--instruct` on the command line or `style` in Python.
Choose from `normal` (default), `thinking`, `happy`, `excited`, `serious`, and `shout`.

## Python

```python
from mlx_audio.audio_io import write
from mlx_audio.tts.utils import load

model = load("naklecha/caramel-2")

result = next(model.generate(text="The blue door is open."))
write("speech.wav", result.audio, result.sample_rate)

for chunk in model.generate(
    text="Wait.<p:200> Go.", voice="caramel-2-male", stream=True
):
    print(chunk.samples, chunk.sample_rate, chunk.is_final_chunk)
```

The default voice is `caramel-2-female`. Offline generation ranks four takes
and returns the best one. Set `best_of=1` to skip ranking. Streaming generates
one take and yields 320 ms chunks. The final chunk can be 160 ms.

## License

Copyright 2026 Cloudy Softwares Inc.

[Cloudy](https://cloudy.so) released the Caramel-2 weights and
[inference code](https://huggingface.co/naklecha/caramel-2/blob/c9d3330b16626cbbf49339387c67386326aed792/caramel.py)
under the [Apache License 2.0](https://huggingface.co/naklecha/caramel-2/blob/c9d3330b16626cbbf49339387c67386326aed792/LICENSE).
Cloudy distilled Caramel-2 from OpenBMB's [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2)
(Apache 2.0). See the [upstream notice](https://huggingface.co/naklecha/caramel-2/blob/c9d3330b16626cbbf49339387c67386326aed792/NOTICE)
for attribution requirements.
