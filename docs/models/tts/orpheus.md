# Orpheus

## Read multiple paragraphs aloud

Put a newline between paragraphs. By default, Orpheus skips blank lines and
splits longer paragraphs into segments of up to 300 characters or eight
sentences, whichever comes first. It prefers sentence boundaries, then clause
breaks and spaces.

Each segment gets its own generation budget. By default, Orpheus allows
`max(1200, 80 * text_tokens)` output tokens, where `text_tokens` is the number
of input tokens in that segment. Passing `max_tokens=2000` gives **each**
segment a limit of 2,000 tokens. If you hear a cut-off sentence and see a
`reached max_tokens` warning, raise the limit or split the paragraph earlier.

## Play the whole passage

Collect every nonempty result in order, then play the joined waveform once
at the sample rate returned by the model.

```python
import numpy as np
import sounddevice as sd

from mlx_audio.tts.utils import load_model

model = load_model("mlx-community/orpheus-3b-0.1-ft-bf16")
text = (
    "At sunrise, we packed our bags and walked down to the harbor. "
    "The first ferry was waiting at the pier.\n"
    "By noon, we had reached the island. "
    "We climbed the hill to the lighthouse."
)

results = [r for r in model.generate(text=text, voice="tara") if r.audio.size]
audio = np.concatenate([np.asarray(r.audio) for r in results])
sd.play(audio, samplerate=results[0].sample_rate)
sd.wait()
```

## Play as audio arrives

Reuse the imports, `model` and `text` above. Keep one output stream open across
all segments. Only the last chunk of the entire passage has `is_final_chunk`
set. Play any audio it contains before stopping, and check the flag even
when the chunk is empty.

```python
with sd.OutputStream(samplerate=model.sample_rate, channels=1, dtype="float32") as output:
    for chunk in model.generate(text=text, voice="tara", stream=True):
        if chunk.audio.size:
            output.write(np.asarray(chunk.audio, dtype=np.float32))
        if chunk.is_final_chunk:
            break
```
