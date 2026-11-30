# HunyuanVideo-Foley

Tencent's [HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley)
watches a silent video and generates the sound that goes with it: footsteps when a
foot lands, a splash when something hits the water. An optional text prompt steers
what you hear. This is the XXL model, the largest one Tencent released.

SigLIP2 reads what is on screen at 8 fps, Synchformer reads motion timing at 25 fps,
CLAP reads the prompt, an 18 + 36 block flow-matching transformer generates audio
latents at 50 Hz, and a DAC VAE decoder turns them into 48 kHz mono audio. Videos
longer than 15 seconds, the longest clip the model was trained on, are generated in
overlapping windows joined with a 1 second crossfade.

| Model | Size | Notes |
|---|---|---|
| [`mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit`](https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit) | 6.6 GB | 8-bit generator, encoders and decoder in full precision |

Measured on an M3 Max (36 GB), whole pipeline with the model loaded:

| 8 s clip | Time | Peak memory |
|---|---|---|
| 50 steps (default) | 60 s | 8.6 GB |
| `--fast` | 35 s | 8.6 GB |

For comparison, the upstream PyTorch generator alone takes 116 s for the same clip on MPS.

## Install

Reading video needs PyAV and Pillow:

```bash
pip install -U "mlx-audio[v2a]"
```

## Generate

```bash
python -m mlx_audio.v2a.generate \
    --model mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit \
    --video skateboard.mp4 \
    --prompt "skateboard wheels on concrete" \
    --output skateboard.wav \
    --mux skateboard_with_sound.mp4
```

```python
from mlx_audio.v2a import load

model = load("mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit")

for result in model.generate("skateboard.mp4", "skateboard wheels on concrete"):
    print(result.audio.shape, result.sample_rate)  # (samples,), 48000
```

`--start` and `--duration` select the interval for the generated WAV. With
`--mux`, the output keeps the full video and plays that audio at the selected
start time. Choose distinct paths for the input video, WAV and muxed output.

## Options

| Option | Default | Effect |
|---|---|---|
| `--prompt` | empty | What the sound should be; the picture alone often suffices |
| `--negative-prompt` | `noisy, harsh` | Sounds to steer away from (upstream default) |
| `--steps` | 50 | Sampling steps (upstream default) |
| `--guidance` | 4.5 | Classifier-free guidance scale (upstream default) |
| `--solver` | `euler` | `euler` as upstream, or `ab2`, a second-order solver with the same cost per step |
| `--cfg-until` | 1.0 | Fraction of steps with guidance; later steps run one branch, half the work |
| `--fast` | off | `--solver ab2 --steps 30 --cfg-until 0.8`: about half the compute (35 s instead of 60 s for an 8 s clip) |
| `--seed` | 0 | Random seed; each window adds its index |

## Accuracy

Every module was checked against the upstream PyTorch code on the real weights
(relative error, float32): generator forward pass 6.5e-6, DAC decoder 2.1e-6, CLAP
3e-6, SigLIP2 2.4e-6, Synchformer 1.2e-6. Frames are sampled on the video
presentation timeline and resized using the upstream preprocessing settings.
With the same features and noise, the 8-bit model lands within 2 % of the
PyTorch bf16 latents, and objective scores (audio-visual sync
DeSync, CLAP prompt match, Audiobox Aesthetics PQ) match PyTorch.

`--fast` was chosen from a sampler study: 4 clips, 2 seeds each, scored with
DeSync (audio-visual offset, lower is better), CLAP prompt match and Audiobox PQ.

| Sampler | Compute | DeSync | CLAP | PQ |
|---|---|---|---|---|
| Euler, 50 steps (default) | 100 % | 0.59 | 0.38 | 6.11 |
| AB2, 30 steps | 60 % | 0.58 | 0.39 | 5.98 |
| AB2, 30 steps, guidance on 80 % (`--fast`) | 54 % | 0.52 | 0.39 | 5.99 |

The differences are within the spread between seeds.

## Convert

The weights were converted with
[hunyuanvideo-foley-mlx](https://github.com/realAllenSong/hunyuanvideo-foley-mlx)
from [`tencent/HunyuanVideo-Foley`](https://huggingface.co/tencent/HunyuanVideo-Foley)
(`hunyuanvideo_foley_xxl.pth`, `vae_128d_48k.pth`, `synchformer_state_dict.pth`),
[`google/siglip2-base-patch16-512`](https://huggingface.co/google/siglip2-base-patch16-512)
and [`laion/larger_clap_general`](https://huggingface.co/laion/larger_clap_general).

## Licenses and copyright notices

Tencent Hunyuan is licensed under the Tencent Hunyuan Community License Agreement,
Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of “Tencent Hunyuan”
are owned by Tencent or its affiliate.

The agreement covers the HunyuanVideo-Foley model and its MLX port. Its territory
excludes the European Union, the United Kingdom and South Korea. Section 3 specifies
the agreement copy and notice that accompany redistribution.
[Tencent Hunyuan Community License Agreement](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley/blob/df7b005/LICENSE)

- **MLX port of HunyuanVideo-Foley by realAllenSong.** Copyright © 2026 Zhiyuan Song.
  The port adapts Tencent's inference code at commit `df7b005`. Its attribution terms
  also cover weights converted with the port. [MLX port](https://github.com/realAllenSong/hunyuanvideo-foley-mlx) · [Port attribution notice](https://github.com/realAllenSong/hunyuanvideo-foley-mlx/blob/main/NOTICE)
- **Synchformer.** Copyright © 2024 Vladimir Iashin. Tencent lists this component under
  the MIT License. [Upstream third-party notice and MIT license](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley/blob/df7b005/NOTICE)
- **SigLIP2 and CLAP encoder weights.** Both checkpoints are licensed under Apache 2.0.
  [Google SigLIP2 model card](https://huggingface.co/google/siglip2-base-patch16-512) · [LAION CLAP model card](https://huggingface.co/laion/larger_clap_general)
