# ZONOS3-Small

An MLX port of [Zyphra/ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small)
(Apache-2.0), a mixture-of-experts audio language model with 61B parameters, 3.9B of
them active per token. It speaks text, clones voices, transcribes, translates speech,
answers questions about audio and generates sounds, at 44.1 kHz.

| Weights | Experts | Size | Memory |
|---|---|---|---|
| `ZONOS3-Small-nvfp4` | Zyphra's calibrated 4-bit NVFP4 | 40 GB | 64 GB Mac |
| `ZONOS3-Small-8bit` | Zyphra's 8-bit | 66 GB | 96 GB Mac or larger |

Both keep the released quantized values exactly; nothing is requantized. Dense weights
stay in bfloat16.

## Speech

```python
from mlx_audio.audio_io import write
from mlx_audio.tts import load

model = load("mlx-community/ZONOS3-Small-nvfp4")
result = next(model.generate("Hello from ZONOS3 Small. [laughs] It runs on a Mac."))
write("hello.wav", result.audio, result.sample_rate)
```

- `ref_audio` (1 to 240 s) clones a voice; `ref_text` is its optional transcript.
- For a dialogue, pass a list of clips and label the text:
  `"[speaker:1] Hi! [speaker:2] Hello."`
- `instruct` describes the voice or delivery in words.
- `[pause:1.5]` inserts a pause. Event tags such as `[laughs]` are respelled as trained.
- `stream=True` yields audio every `streaming_interval` seconds.
- The language follows the text. Write numbers as words when their reading matters:
  Zyphra's optional text normalizer is not included.

```bash
python -m mlx_audio.tts.generate --model mlx-community/ZONOS3-Small-nvfp4 \
  --text "Hello there." --ref_audio voice.wav
```

## Transcription, translation, chat and sounds

```python
model.transcribe("talk.wav").text
model.transcribe("meeting.wav", speaker_labels=True).text
model.translate("talk_es.wav", language="English").text
model.chat([{"role": "user", "content": [{"audio": "talk.wav"}, "What is this about?"]}]).text
sound = next(model.generate_sound("Rain on a tin roof, distant thunder.", max_seconds=10))
```

A clip to transcribe can be up to 300 s; pass earlier text as `context` to continue a
longer recording. On an M4 Pro with 64 GB, the 4-bit model transcribed 239 s of audio in
77 s, and a 239 s voice reference took 54 s to read; memory peaked at 44 GB.

## Not ported

Text streamed into one running utterance, continuing existing audio (both need parts of
the release this port leaves out), and batched serving.

## Conversion

Choose one expert format (`nvfp4`, `q8`, or `bf16`) before downloading. The
NVFP4 example needs about 40 GB for the source files and another 40 GB for
the converted model. Use a new output directory for each conversion.

```bash
experts=nvfp4
hf download Zyphra/ZONOS3-Small \
  zonos3/config.json zonos3/tokenizer.json \
  zonos3/lm_dense.safetensors "zonos3/lm_experts_${experts}.safetensors" \
  zonos3/wave_encoder.safetensors zonos3/refcomp.safetensors \
  zonos3/codec_decoder.safetensors --local-dir ZONOS3-Small
python -m mlx_audio.tts.models.zonos3_small.convert \
  ZONOS3-Small/zonos3 "ZONOS3-Small-mlx-${experts}" --experts "$experts"
```

Set `experts=q8` for 8-bit weights. The `bf16` conversion (about 125 GB of
output) has only been tested on a small random model.
