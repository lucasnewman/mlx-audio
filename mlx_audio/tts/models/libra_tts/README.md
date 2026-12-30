# Libra-TTS

[Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) is a 0.3B-parameter multilingual text-to-speech model producing 24 kHz mono speech across 16 languages and 8 voices, with a bundled causal 12 Hz codec decoder.

## Installation

```bash
pip install -U mlx-audio
```

For Japanese kanji readings, optionally install `pyopenjtalk`:

```bash
pip install pyopenjtalk
```

## Quick Start

### CLI

```bash
python -m mlx_audio.tts.generate \
  --model Ekam/Libra-TTS \
  --text "Some days, the smallest moments are the ones we remember." \
  --voice nina
```

### Python

```python
from mlx_audio.tts.utils import load
from mlx_audio.audio_io import write

model = load("Ekam/Libra-TTS")
for result in model.generate(
    text="Hello from Libra-TTS.",
    voice="nina",
    lang_code="auto",
    style="warm",
    pace="slow",
    seed=0,
):
    write("hello.wav", result.audio, result.sample_rate)
```

## Voices

`nina` (default), `sofia`, `aliya`, `maya`, `omar`, `jon`, `bob`, `sam` (also available via `model.voices`).

## Languages

16 languages: `en`, `zh`, `ja`, `ko`, `de`, `fr`, `es`, `it`, `pt`, `ru`, `ar`, `hi`, `pa`, `bn`, `ur`, `id`.

Pass `lang_code="auto"` (default in Python) to detect each sentence's language from its script, or pass an explicit ISO code / language name (e.g. `lang_code="fr"` or `lang_code="french"` for Latin-script languages other than English).

## Styles, Pace, and Inline Tags

- **Styles** (`style` or `instruct`): `warm`, `cheerful`, `excited`, `sad`, `frightened`, `calm`, `serious`, `wry`, `tender`, `whispering`, `dramatic`, `documentary` (or any trained phrasing from `model.config.styles`).
- **Pace** (`pace`): `"slow"` or `"fast"` (requires a style; CLI users can also pass `--instruct "warm, slow"`).
- **Inline tags**: `<laugh>`, `<chuckle>`, `<sigh>`, `<short pause>`, `<long pause>`, and other tags listed in `model.tags`.

## License

Apache 2.0 (see [Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS)).
