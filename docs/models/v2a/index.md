# Video-to-Audio

Video-to-audio models generate the soundtrack for a video: they watch the picture,
optionally read a text prompt, and produce sound effects in sync with what happens
on screen (foley).

| Model | Output | Models | Key features |
|---|---|---|---|
| [HunyuanVideo-Foley](hunyuanvideo-foley.md) | 48 kHz mono | [XXL 8-bit](https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit) | Picture- and prompt-driven foley, any length in 15 s windows, writes the video back with sound |

```bash
pip install -U "mlx-audio[v2a]"
python -m mlx_audio.v2a.generate \
  --model mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit \
  --video clip.mp4 \
  --output clip.wav \
  --mux clip_with_sound.mp4
```
