# MT-Sidon

MT-Sidon restores each detected speaker in a noisy or reverberant recording to a separate mono track at 24 kHz. It uses Nemotron's speaker activity estimates to condition a fine-tuned w2v-BERT encoder, then decodes one speaker at a time. [Original model card](https://huggingface.co/sarulab-speech/MT-Sidon)

## Python

```python
from mlx_audio.audio_io import write
from mlx_audio.sts import load

model = load("sarulab-speech/MT-Sidon", strict=True)
result = model.separate("meeting.wav")
for i, track in enumerate(result.speakers, 1):
    write(f"speaker_{i}.wav", track, result.sample_rate)
```

The upstream FP32 safetensors load directly. On first use, the separator also loads the [MLX Nemotron-3-Diarization checkpoint](https://huggingface.co/mlx-community/Nemotron-3-Diarization). To use a local copy, set `model.config.diarizer` to its directory before calling `separate`.

For NumPy or MLX input, pass `sample_rate` and use `[samples]` or `[samples, channels]` layout. Multichannel recordings are mixed to mono. To preserve floating-point source samples, pass an array. File inputs use mlx-audio’s shared audio decoder. The result has shape `[speakers, samples]`, with speakers ordered by their first detected activity.

## CLI

```bash
python -m mlx_audio.sts.generate \
  --model sarulab-speech/MT-Sidon --audio meeting.wav --output-path out/meeting.wav
```

The command writes `out/meeting_speaker_1.wav`, `out/meeting_speaker_2.wav`, and so on.

- **Up to 120 seconds.** Automatic separation restores up to four speakers with more than one second of detected speech. If none qualify, it restores the most active channel. Set `speakers=2` in Python or pass `--speakers 2` to restore a known number of speakers. The diarizer has eight channels and the separator was trained on mixtures of up to four speakers.
- **Longer recordings.** A streaming diarization pass tracks speakers across the recording. The separator restores up to four speakers per 30-second window, joins their latents and decodes a continuous track for each speaker. Outputs end on the last complete 20 ms frame. A recording with no qualifying speech yields zero tracks.

For close numerical comparisons on an M5 GPU, set `MLX_ENABLE_TF32=0` before starting Python. This selects full-precision FP32 matrix multiplication.

This port covers dialogue separation and restoration. Enrollment-based target selection is available in the [upstream inference tools](https://github.com/sarulab-speech/Sidon/tree/main/src/sidon/mtsidon).

MT-Sidon weights are licensed for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [Sidon reference code](https://github.com/sarulab-speech/Sidon/blob/main/LICENSE) uses the MIT license. The separate diarizer weights are subject to [NVIDIA's license](https://huggingface.co/nvidia/Nemotron-3-Diarization).
