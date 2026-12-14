# Irodori TTS

Flow Matching-based Japanese TTS model, ported to MLX.
Uses a Rectified Flow DiT over continuous DACVAE latents (48kHz).
Architecture and training follow [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/).

v5 conditions one joint-attention DiT on five inputs -- the text with its tags,
a speaker reference, a Voice caption, a Style caption and the audio a
continuation follows -- each of which can be absent and each with its own
classifier-free guidance.

Original: [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)

## Models

### v5 (recommended)

v5 is the largest change to Irodori-TTS so far. The Voice caption (who speaks)
and the Style caption (how it is spoken) are separate conditions with separate
guidance, tags written inside the text control delivery and non-verbal sounds
where they stand, the model can continue an existing recording, and one
generation covers up to 60 seconds. Emoji-based control is gone; use tags.

| Model | HuggingFace | Conditioning |
|---|---|---|
| `mlx-community/Irodori-TTS-v5-Small-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16) | Voice cloning + VoiceDesign + Style caption + tags + continuation + automatic duration |
| `mlx-community/Irodori-TTS-v5-Small-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-8bit) | Voice cloning + VoiceDesign + Style caption + tags + continuation + automatic duration |
| `mlx-community/Irodori-TTS-v5-Small-MF-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-MF-fp16) | Voice cloning + Style caption + tags + continuation + automatic duration (4-step, MeanFlow) |
| `mlx-community/Irodori-TTS-v5-Small-MF-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-MF-8bit) | Voice cloning + Style caption + tags + continuation + automatic duration (4-step, MeanFlow) |

A request takes its voice from **one** source: reference audio *or* a Voice
caption, never both. To change the delivery of a cloned voice, combine the
reference with a Style caption and tags.

### v4.1

v4.1-Small is a single unified model: voice cloning, VoiceDesign and automatic
duration prediction in one checkpoint. A MeanFlow-distilled variant (`-MF`) is
also available for 4-step inference instead of the usual 40 steps.

| Model | HuggingFace | Conditioning |
|---|---|---|
| `mlx-community/Irodori-TTS-v4.1-Small-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v4.1-Small-fp16) | Voice cloning + VoiceDesign + automatic duration |
| `mlx-community/Irodori-TTS-v4.1-Small-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v4.1-Small-8bit) | Voice cloning + VoiceDesign + automatic duration |
| `mlx-community/Irodori-TTS-v4.1-Small-MF-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v4.1-Small-MF-fp16) | Voice cloning + VoiceDesign + automatic duration (4-step, MeanFlow) |

### v4

| Model | HuggingFace | Conditioning |
|---|---|---|
| `mlx-community/Irodori-TTS-v4-Small-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v4-Small-fp16) | Voice cloning + VoiceDesign + automatic duration |
| `mlx-community/Irodori-TTS-v4-Small-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v4-Small-8bit) | Voice cloning + VoiceDesign + automatic duration |
| `mlx-community/Irodori-TTS-v4-Large-bf16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v4-Large-bf16) | Voice cloning + VoiceDesign + automatic duration |
| `mlx-community/Irodori-TTS-v4-Large-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-v4-Large-8bit) | Voice cloning + VoiceDesign + automatic duration |

v4-Large shares v4-Small's architecture but swaps the shared text/caption
backbone from ModernBERT-ja-310m to the bidirectional text encoder half of
[T5Gemma2](https://huggingface.co/google/t5gemma-2-1b-1b) (`PretrainedTextBackbone`
dispatches on the embedded backbone config's `model_type`). Use `bf16`, not
`fp16`: like other Gemma-family models, T5Gemma2's activations routinely
exceed fp16's range mid-stack, and while a clip keeps that finite rather than
NaN, it still measurably degrades output quality -- bf16 (this backbone's
native training/inference precision) does not have that problem and costs
nothing extra in size.

### v3

| Model | HuggingFace | Conditioning |
|---|---|---|
| `mlx-community/Irodori-TTS-500M-v3-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-v3-fp16) | Voice cloning + automatic duration |
| `mlx-community/Irodori-TTS-500M-v3-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-v3-8bit) | Voice cloning + automatic duration |
| `mlx-community/Irodori-TTS-600M-v3-VoiceDesign-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-600M-v3-VoiceDesign-fp16) | Voice cloning + VoiceDesign (dual conditioning) |
| `mlx-community/Irodori-TTS-600M-v3-VoiceDesign-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-600M-v3-VoiceDesign-8bit) | Voice cloning + VoiceDesign (dual conditioning) |

### v2

| Model | HuggingFace | Conditioning |
|---|---|---|
| `mlx-community/Irodori-TTS-500M-v2-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-v2-fp16) | Voice cloning (reference audio) |
| `mlx-community/Irodori-TTS-500M-v2-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-v2-8bit) | Voice cloning (reference audio) |
| `mlx-community/Irodori-TTS-500M-v2-4bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-v2-4bit) | Voice cloning (reference audio) |
| `mlx-community/Irodori-TTS-500M-v2-VoiceDesign-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-v2-VoiceDesign-fp16) | Voice design (text description) |
| `mlx-community/Irodori-TTS-500M-v2-VoiceDesign-8bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-v2-VoiceDesign-8bit) | Voice design (text description) |
| `mlx-community/Irodori-TTS-500M-v2-VoiceDesign-4bit` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-v2-VoiceDesign-4bit) | Voice design (text description) |

### v1

| Model | HuggingFace |
|---|---|
| `mlx-community/Irodori-TTS-500M-fp16` | [link](https://huggingface.co/mlx-community/Irodori-TTS-500M-fp16) |

## Usage (v5)

### Voice cloning

```python
from mlx_audio.tts.generate import generate_audio

generate_audio(
    model="mlx-community/Irodori-TTS-v5-Small-fp16",
    text="おはようございます。今日も一日、よろしくお願いします。",
    ref_audio="speaker.wav",
    file_prefix="output",
)
```

Several clips of the same speaker are encoded separately and concatenated,
which matches training better than one long uninterrupted recording (up to 120
seconds in total):

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v5-Small-fp16",
    text="おはようございます。",
    ref_audio=["speaker_1.wav", "speaker_2.wav", "speaker_3.wav"],
    file_prefix="output",
)
```

### VoiceDesign and Style captions

The Voice caption describes the speaker, the Style caption how the whole
utterance is delivered. Either can be written in Japanese or English, and the
Style caption works with a designed voice and with a cloned one:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v5-Small-fp16",
    text="本日はお越しいただき、誠にありがとうございます。",
    voice_caption="温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。",
    style_caption="落ち着いた丁寧な話し方。一定のペースで、明瞭に語る。",
    file_prefix="output",
)
```

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v5-Small-fp16",
    text="おはようございます！",
    ref_audio="speaker.wav",
    style_caption="明るく元気な話し方。テンポはやや速めで、はきはきと発音する。",
    file_prefix="output",
)
```

`instruct` (also `--instruct` on the command line) supplies the Style caption
when you provide a speaker reference and the Voice caption otherwise.
An explicit caption takes precedence for its own role. For example, you can
combine `instruct` with `style_caption` to design a voice and set its delivery.

### Tags

Tags are written inside the text, in the same format as
[fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3): free-form
`[...]` tags describe delivery or a non-verbal sound at the place where they
stand, and scoped `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`,
`<stress>` and `<forceful>` tags apply to the exact span they enclose. Text
without any tags tends to be read flatly, because most of the training data is
tagged, so even one delivery tag at the start makes a difference.

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v5-Small-fp16",
    text="[calm, matter-of-fact]手続きは以上です。[pause]"
         "[gentle, reassuring]何かあれば、いつでも聞いてくださいね。",
    ref_audio="speaker.wav",
    file_prefix="output",
)
```

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v5-Small-fp16",
    text="[stern, commanding]いいか、<emphasis>必ず時間通りに</emphasis>来い。",
    ref_audio="speaker.wav",
    file_prefix="output",
)
```

Tags have their own guidance scale (`cfg_scale_tag`, 5.0 by default) on their
own interval. Upstream's
[frequent tags](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tags.csv)
and [tag examples](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tag_examples.md)
list descriptions that work reliably.

The duration predictor is tag-aware, so tags change the predicted length: a
`<slow>` span takes longer than the same words without it, and a `[sigh]`
counts as an event of its own.

### Continuation

Give an existing recording and its transcript, and the model generates the
speech that follows it in the same voice and recording conditions. Only the new
audio is returned, with no discontinuity at the seam.

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v5-Small-fp16",
    text="[soft breathy chuckle]<emphasis>全然</emphasis>読めない字で。",
    original_text="[relaxed, conversational]この前、久しぶりに実家に帰ったんですよ。",
    continuation_audio="first_part.wav",
    file_prefix="output",
)
```

`original_text` is the transcript of the recording and `text` what comes next;
the predicted length covers the new text only. The preceding audio and the new
audio share the 60-second limit, so a longer recording is cropped to its most
recent part.

### Length

Each call generates one clip of up to 60 seconds. For longer passages, split
the text yourself and use [continuation](#continuation) for each subsequent
clip. Keep the combined transcript and new text within the 1,024-token limit.

Without `seconds`, the duration predictor sets the length and
`duration_scale` stretches its estimate.

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v5-Small-fp16",
    text="今日はいい天気ですね。",
    ref_audio="speaker.wav",
    duration_scale=1.1,  # >1 longer, <1 shorter
    file_prefix="output",
)
```

### MeanFlow (4-step inference)

The `-MF` models run 4 steps instead of 40, with classifier-free guidance baked
into the distillation, so the guidance and schedule options (`cfg_scale_*`,
`cfg_guidance_mode`, `t_schedule_mode`, `sway_coeff`, ...) are ignored. They
were distilled without Voice captions and reject one; use reference audio, with
a Style caption and tags for the delivery.

### Guidance and sampling

Each condition has its own scale and its own interval of flow time (t=1 is
noise). The defaults match upstream:

| Option | Default | Guided for |
|---|---|---|
| `cfg_scale_text` | 3.0 | `cfg_min_t` (0.5) to `cfg_max_t` (1.0) |
| `cfg_scale_speaker` | 5.0 | `cfg_min_t` to `cfg_max_t` |
| `cfg_scale_voice` | 3.0 | `cfg_min_t_voice` (0.7) to `cfg_max_t` |
| `cfg_scale_style` | 5.0 | `cfg_min_t_style` (0.7) to `cfg_max_t` |
| `cfg_scale_tag` | 5.0 | `cfg_min_t_tag` (0.7) to `cfg_max_t` |

`cfg_guidance_mode="independent"` (the default) evaluates every condition that
is guided at a step; `"alternating"` takes them in turn, one per step, which is
cheaper and applies each term on only some of the steps. `0` switches a
condition's guidance off. `speaker_kv_scale` strengthens the speaker identity
by scaling the speaker keys and values while `t >= speaker_kv_min_t` (0.9).

## Usage (v1-v4.1)

### Voice cloning

```python
from mlx_audio.tts.generate import generate_audio

generate_audio(
    model="mlx-community/Irodori-TTS-v4.1-Small-fp16",
    text="今日はいい天気ですね。",
    ref_audio="speaker.wav",
    file_prefix="output",
)
```

```bash
python -m mlx_audio.tts.generate \
  --model mlx-community/Irodori-TTS-v4.1-Small-fp16 \
  --text "今日はいい天気ですね。" \
  --ref_audio speaker.wav
```

### VoiceDesign

#### v4 / v4.1 VoiceDesign

Caption only:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v4.1-Small-fp16",
    text="今日はいい天気ですね。",
    instruct="落ち着いた女性の声で、近い距離感でやわらかく自然に読み上げてください。",
    file_prefix="output",
)
```

Style-controlled voice cloning with reference speech + caption:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v4.1-Small-fp16",
    text="今日はいい天気ですね。",
    ref_audio="speaker.wav",
    instruct="深く傷つき、今にも泣き出しそうな様子。声が震えており、悲痛なトーンで弱々しく話す。",
    file_prefix="output",
)
```

#### v3 VoiceDesign

Caption only:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-600M-v3-VoiceDesign-fp16",
    text="今日はいい天気ですね。",
    instruct="落ち着いた女性の声で、近い距離感でやわらかく自然に読み上げてください。",
    file_prefix="output",
)
```

```bash
python -m mlx_audio.tts.generate \
  --model mlx-community/Irodori-TTS-600M-v3-VoiceDesign-fp16 \
  --text "今日はいい天気ですね。" \
  --instruct "落ち着いた女性の声で、近い距離感でやわらかく自然に読み上げてください。"
```

Style-controlled voice cloning with reference speech + caption:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-600M-v3-VoiceDesign-fp16",
    text="今日はいい天気ですね。",
    ref_audio="speaker.wav",
    instruct="深く傷つき、今にも泣き出しそうな様子。声が震えており、悲痛なトーンで弱々しく話す。",
    file_prefix="output",
)
```

```bash
python -m mlx_audio.tts.generate \
  --model mlx-community/Irodori-TTS-600M-v3-VoiceDesign-fp16 \
  --text "今日はいい天気ですね。" \
  --ref_audio speaker.wav \
  --instruct "深く傷つき、今にも泣き出しそうな様子。声が震えており、悲痛なトーンで弱々しく話す。"
```

#### v2 VoiceDesign

Caption only (reference audio is not supported):

```python
generate_audio(
    model="mlx-community/Irodori-TTS-500M-v2-VoiceDesign-fp16",
    text="今日はいい天気ですね。",
    instruct="落ち着いた、近い距離感の女性話者",
    file_prefix="output",
)
```

```bash
python -m mlx_audio.tts.generate \
  --model mlx-community/Irodori-TTS-500M-v2-VoiceDesign-fp16 \
  --text "今日はいい天気ですね。" \
  --instruct "落ち着いた、近い距離感の女性話者"
```

## v4 / v4.1 Features

### Shared pretrained text encoder

v4 replaces the two scratch-trained text/caption encoders with a single
pretrained backbone feeding separate projectors --
[ModernBERT-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m)
for v4/v4.1-Small, the bidirectional text encoder half of
[T5Gemma2](https://huggingface.co/google/t5gemma-2-1b-1b) for v4-Large. The
backbone weights and its tokenizer are bundled in the converted model, so no
extra download happens at inference time.

### Multi-clip reference audio (up to 120s)

v4 was trained with up to 120 seconds of reference audio. Passing a list encodes
each clip separately and concatenates them, which matches training better than
one long uninterrupted recording:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v4.1-Small-fp16",
    text="今日はいい天気ですね。",
    ref_audio=["speaker_1.wav", "speaker_2.wav", "speaker_3.wav"],
    file_prefix="output",
)
```

`max_ref_seconds` overrides the checkpoint's 120s budget; the reference is
trimmed to it after concatenation.

### MeanFlow (4-step inference)

A MeanFlow-distilled checkpoint (`flow_parameterization="meanflow"` in its
config, e.g. `Irodori-TTS-v4.1-Small-MF`) is detected automatically — no
extra arguments are needed. It runs 4 Euler steps by default instead of 40,
and bakes classifier-free guidance into distillation, so the RF-only
sampling controls (`cfg_scale_*`, `cfg_guidance_mode`, `t_schedule_mode`,
`sway_coeff`, ...) are ignored for these checkpoints:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-v4.1-Small-MF-fp16",
    text="今日はいい天気ですね。",
    ref_audio="speaker.wav",
    file_prefix="output",
)
```

`num_steps` can still be overridden to trade quality for speed.

## v3 Features

### Automatic Duration Prediction

v3 base models include an integrated duration predictor that automatically estimates
output length from the input text and reference audio. When `--seconds` is omitted,
the duration is predicted automatically:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-500M-v3-fp16",
    text="今日はいい天気ですね。",
    ref_audio="speaker.wav",
    file_prefix="output",
    # seconds is auto-predicted; use duration_scale to adjust
    duration_scale=1.0,  # >1 longer, <1 shorter
)
```

### Sway Sampling

For faster inference, Sway Sampling can be combined with fewer Euler steps:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-500M-v3-fp16",
    text="今日はいい天気ですね。",
    ref_audio="speaker.wav",
    file_prefix="output",
    num_steps=6,
    t_schedule_mode="sway",
    sway_coeff=-1.0,
)
```

## Memory requirements

### v5

v5 needs about **6 GB** of unified memory at fp16 and **5 GB** at 8bit, from a
short utterance up to the full 60 seconds and in either guidance mode.

### v1-v4.1

The default `sequence_length=750` requires approximately 24GB of unified memory.
On 16GB machines, use reduced settings:

```python
generate_audio(
    model="mlx-community/Irodori-TTS-500M-v3-fp16",
    text="こんにちは。",
    ref_audio="speaker.wav",
    sequence_length=300,
    cfg_guidance_mode="alternating",
    file_prefix="output",
)
```

Approximate memory usage with `cfg_guidance_mode="alternating"`:

| sequence_length | Memory | Audio length |
|---|---|---|
| 100 | ~2GB | ~4s |
| 300 | ~2GB | ~12s |
| 400 | ~3GB | ~16s |

With `cfg_guidance_mode="independent"` (default), multiply memory by ~3.

## Notes

- v5 uses [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
  and bundles two independent ModernBERT-ja-310m backbones (one for the text,
  one for the captions), so its weights are roughly 1 GB larger than v4.1 at
  the same precision.
- v5 normalizes reference audio to -16 LUFS per clip, the level its training
  data was prepared at; `ref_normalize_db=None` leaves the level alone and only
  scales a clip down when it peaks above 1.0.
- v5 does not accept a Voice caption together with reference audio, and a
  continuation needs `original_text` and `continuation_audio` together. Both
  raise instead of silently ignoring one of the inputs.
- v4 and v4.1 use [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
  and bundle a pretrained text encoder (ModernBERT-ja-310m for v4/v4.1-Small,
  T5Gemma2 for v4-Large), so their weights are roughly 1 GB (v4-Small) to
  several GB (v4-Large) larger than v3 at the same precision.
- v3 uses [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
  and includes an integrated duration predictor for automatic output length estimation.
- v2 uses [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
  and is bundled in the converted model weights.
- v1 uses `facebook/dacvae-watermarked`.

  Every published checkpoint bundles its DACVAE codec locally under
  `dacvae/` inside the converted model directory; `Model.post_load_hook`
  falls back to downloading `model.config.dacvae_repo` from HuggingFace only
  when that local directory is missing, and that fallback currently only
  works for a codec repo that itself ships `model.safetensors` +
  `config.json` in MLX layout — the upstream `facebook/dacvae-watermarked`
  and `Aratako/Semantic-DACVAE-Japanese-32dim` repos ship a raw PyTorch
  `weights.pth` instead, so in practice the codec must be bundled.

## License

MIT License. See [Aratako/Irodori-TTS-500M-v3](https://huggingface.co/Aratako/Irodori-TTS-500M-v3) for details.
