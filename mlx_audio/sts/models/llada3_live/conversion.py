"""Package the components together without the upstream Transformers code."""

import shutil
from pathlib import Path

from .config import ModelConfig


def prepare_config(config, model_path):
    components = ModelConfig.from_dict({**config, "model_path": model_path})
    result = {"model_type": "llada3_live"}
    for name in ("thinker", "talker"):
        cfg = getattr(components, name)
        if cfg:
            result[name] = {
                key: value
                for key, value in cfg.items()
                if key
                not in (
                    "auto_map",
                    "model_path",
                    "architectures",
                    "transformers_version",
                )
            }
    if "quantization" in config:
        result["quantization"] = config["quantization"]
    return result


def copy_supporting_files(source, destination):
    paths = (
        ["tokenizer.json"]
        if (source / "tokenizer.json").is_file()
        else ["thinker/tokenizer.json", "talker/tokenizer.json", "router/mapping.json"]
    )
    for path in paths:
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / path, target)


def write_model_card(destination, source, model_id, config):
    upstream = "https://huggingface.co/inclusionAI/LLaDA3.0-Live"
    call = (
        'model.generate("question.wav")'
        if config.get("thinker")
        else 'model.generate(text="Hello!")'
    )
    Path(destination, "README.md").write_text(
        "---\nlicense: apache-2.0\nbase_model: inclusionAI/LLaDA3.0-Live\nlibrary_name: mlx-audio\n---\n\n"
        f"# {Path(model_id).name}\n\n"
        f"MLX port of [inclusionAI/LLaDA3.0-Live]({upstream}). "
        "The weights and reference implementation are licensed under "
        "[Apache 2.0](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/LICENSE).\n\n"
        "```python\nfrom mlx_audio.sts.utils import load_model\n\n"
        f"model = load_model({str(model_id)!r})\nresult = {call}\n```\n",
        encoding="utf-8",
    )
