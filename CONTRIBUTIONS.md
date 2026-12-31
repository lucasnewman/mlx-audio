# Contributions

This file acknowledges the original authors and contributors of models ported to mlx-audio.

## Caramel-2 (Text-to-Speech)

- **Original**: [Caramel-2](https://huggingface.co/naklecha/caramel-2) by [Cloudy](https://cloudy.so)
- **Copyright**: 2026 Cloudy Softwares Inc.
- **License**: [Apache 2.0](mlx_audio/tts/models/caramel/README.md#license)

## HunyuanVideo-Foley (Video-to-Audio)

- **Original**: [Tencent-Hunyuan/HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley)
- **Copyright**: Tencent
- **License**: [Tencent Hunyuan Community License](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley/blob/main/LICENSE) (code and weights; not applicable in the EU, UK and South Korea)
- **MLX Port**: realAllenSong ([@realAllenSong](https://github.com/realAllenSong)), from [realAllenSong/hunyuanvideo-foley-mlx](https://github.com/realAllenSong/hunyuanvideo-foley-mlx)

## Fish Audio Drama 3 (Text-to-Speech)

- **Original**: [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3)
- **Copyright**: Fish Audio
- **License**: [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)
- **MLX Port**: Daniel Sticker ([@stickerdaniel](https://github.com/stickerdaniel))

## MiniMax Music 3 (Song Generation)

- **Original**: [MiniMaxAI/MiniMax-Music3](https://huggingface.co/MiniMaxAI/MiniMax-Music3)
- **Copyright**: MiniMax
- **License**: [MiniMax-Music3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/LICENSE)
- **MLX Port**: Adapted from [mikolaj92/minimax-music3-mlx](https://github.com/mikolaj92/minimax-music3-mlx) (Apache-2.0)

## MossFormer2 SE (Speech Enhancement)

- **Original**: [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)
- **Copyright**: Speech Lab, Alibaba Group
- **License**: Apache License 2.0
- **MLX Port**: Dmitry Starkov ([@starkdmi](https://github.com/starkdmi))

## DeepFilterNet (Speech Enhancement)

- **Original**: [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)
- **Copyright**: Hendrik Schröter and contributors
- **License**: MIT / Apache-2.0
- **MLX Port**: Kyle Howells ([@kylehowells](https://github.com/kylehowells))

## NVIDIA NemotronLabs RE-USE (Speech Enhancement)

- **Original**: [nvidia/NVIDIA-NemotronLabs-RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE)
- **Copyright**: NVIDIA Corporation & Affiliates
- **License**: [OpenMDW-1.1](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE/blob/main/LICENSE)
- **MLX Port**: Native convolutional encoder/decoders and bidirectional Mamba-1 with a Metal selective scan.

## Inworld Voice Isolator (Voice Isolation)

- **Original**: [inworld-ai/voice-isolator](https://github.com/inworld-ai/voice-isolator); weights at [inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator)
- **Copyright**: Inworld AI
- **License**: Apache-2.0 (code and weights)
- **MLX Port**: Native band-split dual-path network (rotary time attention and Mamba-1 with a Metal selective scan), offline and streaming.

## Nemotron 3.5 Transcribe (Speech-to-Text)

- **Original**: NVIDIA Nemotron-3.5-Transcribe-30B-A4B-EA; [NeMo Speech](https://github.com/NVIDIA-NeMo/Speech)
- **Copyright**: NVIDIA Corporation
- **License**: Apache-2.0 (adapted NeMo code); [NVIDIA Software and Model Evaluation License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-and-model-evaluation-license/) (early-access weights)
- **Backbone**: Nemotron-H implementation vendored from Apple's MLX-LM (MIT)

## Nemotron 3.5 ASR Streaming (Speech-to-Text)

- **Original**: [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
- **Copyright**: NVIDIA Corporation
- **License**: [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
- **MLX Port**: [@ARahim3](https://github.com/ARahim3)

## Nemotron Unified ASR (Speech-to-Text)

- **Original**: [nvidia/nemotron-labs-unified-asr-0.6b](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b); buffered streaming after [NeMo Speech](https://github.com/NVIDIA-NeMo/Speech)
- **Copyright**: NVIDIA Corporation
- **License**: [OpenMDW-1.1](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b/blob/main/LICENSE.md) (weights); Apache-2.0 (adapted NeMo code)
- **MLX Port**: Tom Vaucourt ([@T0mSIlver](https://github.com/T0mSIlver))

## rumik-oss 1 (Text-to-Speech)

- **Original**: [rumik-ai/rumik-oss-1](https://huggingface.co/rumik-ai/rumik-oss-1)
- **Copyright**: rumik.ai
- **License**: [CC-BY-NC 4.0 with Cohere Labs acceptable-use addendum](https://cohere.com/cohere-labs-cc-by-nc-license) (weights); Mimi codec CC-BY-4.0
- **MLX Port**: Suryansh Shakya ([@nullHawk](https://github.com/nullHawk))

## Phonon-2 (Speech-to-Text)

- **Original**: [FermionResearch/Phonon-2](https://huggingface.co/FermionResearch/Phonon-2)
- **Copyright**: Fermion Research; NVIDIA
- **License**: Apache-2.0 (adapted code); CC-BY-4.0 (weights)
- **MLX Port**: [@atesahmet0](https://github.com/atesahmet0)

## Libra-TTS (Text-to-Speech)

- **Original**: [Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) · [ekambrar100/Libra-TTS](https://github.com/ekambrar100/Libra-TTS)
- **License**: Apache-2.0 (code and weights)
- **Base Architecture**: Distilled from Qwen3-TTS-12Hz-1.7B with bundled 12 Hz causal codec decoder
