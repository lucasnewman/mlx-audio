# Copyright © 2023-2024 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)


import argparse
import ast
import glob
import importlib
import json
import logging
import shutil
from collections.abc import KeysView
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from textwrap import dedent
from typing import Callable, Optional

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten

from mlx_audio.registry import model_type_from_config

# Constants
MODEL_CONVERSION_DTYPES = ["float16", "bfloat16", "float32"]
QUANT_RECIPES = ["mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"]
QUANT_MODES = ["affine", "mxfp4", "nvfp4", "mxfp8"]


class Domain(str, Enum):
    """Supported model domains."""

    TTS = "tts"
    STT = "stt"
    STS = "sts"
    LID = "lid"
    MUSIC = "music"


@dataclass
class DomainConfig:
    """Configuration for a specific domain."""

    name: str
    tags: list[str]
    cli_example: str
    python_example: str


# Domain-specific configurations for HuggingFace uploads
DOMAIN_CONFIGS = {
    Domain.TTS: DomainConfig(
        name="TTS",
        tags=["text-to-speech", "speech", "speech generation", "voice cloning", "tts"],
        cli_example='python -m mlx_audio.tts.generate --model {repo} --text "Hello, this is a test."',
        python_example="""
        from mlx_audio.tts.utils import load_model
        from mlx_audio.tts.generate import generate_audio

        model = load_model("{repo}")
        generate_audio(
            model=model,
            text="Hello, this is a test.",
            ref_audio="path_to_audio.wav",
            file_prefix="test_audio",
        )
        """,
    ),
    Domain.STT: DomainConfig(
        name="STT",
        tags=["speech-to-text", "speech", "transcription", "asr", "stt"],
        cli_example='python -m mlx_audio.stt.generate --model {repo} --audio "audio.wav"',
        python_example="""
        from mlx_audio.stt.utils import load_model
        from mlx_audio.stt.generate import generate_transcription

        model = load_model("{repo}")
        transcription = generate_transcription(
            model=model,
            audio_path="path_to_audio.wav",
            output_path="path_to_output.txt",
            format="txt",
            verbose=True,
        )
        print(transcription.text)
        """,
    ),
    Domain.STS: DomainConfig(
        name="STS",
        tags=[
            "speech-to-speech",
            "speech",
            "audio",
            "speech enhancement",
            "audio separation",
            "sts",
        ],
        cli_example='python -m mlx_audio.sts.generate --model {repo} --audio "audio.wav"',
        python_example="""
        from mlx_audio.sts.utils import load_model
        model = load_model("{repo}")
        # Usage depends on the specific STS model type
        # See model documentation for details
        """,
    ),
    Domain.LID: DomainConfig(
        name="LID",
        tags=["audio-classification", "speech", "language-identification", "lid"],
        cli_example="python -c \"from mlx_audio.lid import load; model = load('{repo}'); print(model.predict(audio))\"",
        python_example="""
        from mlx_audio.lid import load
        from mlx_audio.utils import load_audio

        model = load("{repo}")
        audio = load_audio("path_to_audio.wav", sample_rate=16000)  # LID requires 16kHz
        results = model.predict(audio, top_k=5)
        for lang, prob in results:
            print(f"{lang}: {prob:.1%}")
        """,
    ),
    Domain.MUSIC: DomainConfig(
        name="Music",
        tags=["text-to-audio", "music-generation", "music", "audio"],
        cli_example=(
            "python -m mlx_audio.music.generate --model {repo} "
            '--caption "Warm acoustic pop" --lyrics "[verse]\\nMorning light"'
        ),
        python_example="""
        from mlx_audio.music import load

        model = load("{repo}")
        result = next(model.generate(
            text="Warm acoustic pop",
            lyrics="[verse]\\nMorning light",
        ))
        """,
    ),
}


# Caches for dynamic discovery
_model_types_cache: dict[str, set[str]] = {}
_detection_hints_cache: dict[tuple[str, bool], dict] = {}


def _discover_model_types(domain: str) -> set[str]:
    """Discover available model types by scanning the models directory."""
    models_dir = Path(__file__).parent / domain / "models"
    if not models_dir.exists():
        return set()

    return {
        d.name
        for d in models_dir.iterdir()
        if d.is_dir() and not d.name.startswith("_") and (d / "__init__.py").exists()
    }


def get_model_types(domain: Domain) -> set[str]:
    """Get the set of available model types for a domain."""
    domain_str = domain.value
    if domain_str not in _model_types_cache:
        _model_types_cache[domain_str] = _discover_model_types(domain_str)
    return _model_types_cache[domain_str]


def _get_config_keys(config_class) -> set[str]:
    """Extract field names from a config class (dataclass or regular class)."""
    if is_dataclass(config_class):
        return {f.name for f in fields(config_class)}
    return (
        set(vars(config_class).keys()) if hasattr(config_class, "__dict__") else set()
    )


def _declared_hints(domain: str, model_type: str) -> Optional[dict]:
    """Read literal hints without importing a model. None requests runtime discovery."""
    source = Path(__file__).parent / domain / "models" / model_type / "__init__.py"
    try:
        text = source.read_text(encoding="utf-8")
        if "DETECTION_HINTS" not in text:
            return {}
        tree = ast.parse(text)
        refs = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and n.id == "DETECTION_HINTS"
        ]
        if len(refs) != 1:
            return None
        for node in tree.body:
            if (isinstance(node, ast.Assign) and node.targets == refs) or (
                isinstance(node, ast.AnnAssign) and node.target is refs[0]
            ):
                value = ast.literal_eval(node.value)
                return value if isinstance(value, dict) else None
    except (OSError, SyntaxError, ValueError, TypeError):
        return None
    return None


def _discover_detection_hints(domain: str, *, infer_config_keys: bool = True) -> dict:
    """
    Discover detection hints for all models in a domain.

    Each model can optionally define:
    - DETECTION_HINTS: dict with 'model_type_aliases', 'config_keys',
      'architectures', and 'path_patterns'
    - Or we infer from the ModelConfig class
    """
    hints = {
        "model_type_aliases": {},  # model_type -> set of config aliases
        "config_keys": {},  # model_type -> set of unique config keys
        "architectures": {},  # model_type -> set of architecture patterns
        "path_patterns": {},  # model_type -> set of path patterns
    }

    for model_type in sorted(get_model_types(Domain(domain))):
        hints["path_patterns"][model_type] = {
            model_type,
            model_type.replace("_", ""),
            model_type.replace("_", "-"),
        }
        model_hints = None if infer_config_keys else _declared_hints(domain, model_type)
        if model_hints is None:
            try:
                module = importlib.import_module(
                    f"mlx_audio.{domain}.models.{model_type}"
                )
                if infer_config_keys and hasattr(module, "ModelConfig"):
                    hints["config_keys"][model_type] = _get_config_keys(
                        module.ModelConfig
                    )
                model_hints = getattr(module, "DETECTION_HINTS", {})
            except ImportError:
                if infer_config_keys:
                    model_hints = _declared_hints(domain, model_type)
        if not isinstance(model_hints, dict):
            continue
        for key in hints:
            if key in model_hints:
                hints[key][model_type] = set(model_hints[key])

    return hints


def get_detection_hints(domain: Domain, *, infer_config_keys: bool = True) -> dict:
    """Path and alias matching only need declared hints. Scoring also needs inferred keys."""
    key = (domain.value, infer_config_keys)
    if key not in _detection_hints_cache:
        _detection_hints_cache[key] = _discover_detection_hints(
            domain.value, infer_config_keys=infer_config_keys
        )
    return _detection_hints_cache[key]


def get_model_path(path_or_hf_repo: str, revision: Optional[str] = None) -> Path:
    """
    Ensures the model is available locally.

    Downloads from HuggingFace Hub if the path doesn't exist locally.
    """
    model_path = Path(path_or_hf_repo)

    if not model_path.exists():
        model_path = Path(
            snapshot_download(
                path_or_hf_repo,
                revision=revision,
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "*.py",
                    "*.model",
                    "*.tiktoken",
                    "*.txt",
                    "*.tsv",
                    "*.jinja",
                    "*.jsonl",
                    "*.yaml",
                    "*.wav",
                    "*.pth",
                ],
            )
        )

    return model_path


def load_config(model_path: Path) -> dict:
    """Load model configuration from a path."""
    for name in ("config.json", "modular_model_index.json"):
        config_path = model_path / name
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(f"Config not found at {model_path}")


def _resolve_model_type(model_type: str, domain: Domain) -> Optional[str]:
    """Resolve a config model type to a model implementation in a domain."""
    if not model_type:
        return None

    if model_type in get_model_types(domain):
        return model_type

    aliases = get_detection_hints(domain, infer_config_keys=False).get(
        "model_type_aliases", {}
    )
    for candidate, candidate_aliases in sorted(aliases.items()):
        if model_type in candidate_aliases:
            return candidate

    return None


def _match_by_model_type(model_type: str) -> Optional[Domain]:
    """Try to match a model_type string to a domain."""
    for domain in Domain:
        if _resolve_model_type(model_type, domain):
            return domain

    return None


def _model_identifiers(config: dict) -> tuple[str, ...]:
    """Use the same identifiers for domain detection and model selection."""
    fields = (
        model_type_from_config(config),
        config.get("name"),
        config.get("_class_name"),
    )
    return tuple(value.lower() if isinstance(value, str) else "" for value in fields)


def _match_by_config_keys(config: dict) -> Optional[tuple[Domain, str]]:
    """Try to match config keys to a domain and model type."""
    config_keys = set(config.keys())

    best_match = None
    best_score = 0

    for domain in Domain:
        hints = get_detection_hints(domain)
        for model_type, model_keys in sorted(hints.get("config_keys", {}).items()):
            # Score by number of matching unique keys
            intersection = config_keys & model_keys
            # Weight by how unique the match is (intersection / total model keys)
            if model_keys:
                score = len(intersection) / len(model_keys)
                if score > best_score and score > 0.3:  # Require at least 30% match
                    best_score = score
                    best_match = (domain, model_type)

    return best_match


def _match_by_path(model_path: Path) -> Optional[tuple[Domain, str]]:
    """Match the most specific path pattern to a domain and model type."""
    path_str = str(model_path).lower()
    best_match = None
    best_pattern_length = -1

    for domain in Domain:
        hints = get_detection_hints(domain, infer_config_keys=False)
        for model_type, patterns in sorted(hints.get("path_patterns", {}).items()):
            for pattern in patterns:
                if pattern in path_str and len(pattern) > best_pattern_length:
                    best_match = (domain, model_type)
                    best_pattern_length = len(pattern)

    return best_match


def detect_model_domain(config: dict, model_path: Path) -> Domain:
    """
    Detect the model domain from its configuration and repository path.

    Check family overrides, path hints, registered identifiers, then inferred keys.
    """
    identifiers = _model_identifiers(config)
    model_type = identifiers[0]
    if model_type in {"pocket_tts", "gradium_phonon_tts"}:
        return Domain.TTS
    if model_type in {"mimo_audio", "mt_sidon", "llada3_live", "llada3_live_talker"}:
        return Domain.STS

    # 1. Path pattern matching
    match = _match_by_path(model_path)
    if match:
        return match[0]

    # 2. Resolve known models before importing backends to inspect config keys.
    for identifier in identifiers:
        domain = _match_by_model_type(identifier)
        if domain:
            return domain

    # 3. Config key matching
    match = _match_by_config_keys(config)
    if match:
        return match[0]

    # Default to TTS
    return Domain.TTS


def get_model_type(config: dict, model_path: Path, domain: Domain) -> str:
    """Determine the specific model type within a domain."""
    identifiers = _model_identifiers(config)
    if domain == Domain.TTS and identifiers[0] == "gradium_phonon_tts":
        return "pocket_tts"

    for candidate in identifiers:
        resolved_model_type = _resolve_model_type(candidate, domain)
        if resolved_model_type:
            return resolved_model_type

    # Try config key matching within domain
    hints = get_detection_hints(domain)
    config_keys = set(config.keys())

    best_match = None
    best_score = 0

    for mt, model_keys in sorted(hints.get("config_keys", {}).items()):
        if model_keys:
            intersection = config_keys & model_keys
            score = len(intersection) / len(model_keys)
            if score > best_score:
                best_score = score
                best_match = mt

    if best_match and best_score > 0.3:
        return best_match

    # Try path matching within domain
    path_str = str(model_path).lower()
    for mt, patterns in sorted(hints.get("path_patterns", {}).items()):
        if any(pattern in path_str for pattern in patterns):
            return mt

    # Fallback: return first available model type or "unknown"
    model_types = get_model_types(domain)
    return min(model_types) if model_types else "unknown"


def get_model_class(model_type: str, domain: Domain):
    """Get the model class module for a given model type and domain."""
    module_path = f"mlx_audio.{domain.value}.models.{model_type}"
    try:
        return importlib.import_module(module_path)
    except ImportError as e:
        msg = f"Model type '{model_type}' not supported for {domain.name}. Error: {e}"
        logging.error(msg)
        raise ValueError(msg)


def generate_readme_content(
    upload_repo: str, hf_path: str, domain: Domain
) -> tuple[list[str], str]:
    """Generate README content and tags for the model card."""
    from mlx_audio.version import __version__

    config = DOMAIN_CONFIGS[domain]

    tags = ["mlx"] + config.tags
    tags.append("mlx-audio")

    content = dedent(f"""\
        # {upload_repo}

        This model was converted to MLX format from [`{hf_path}`](https://huggingface.co/{hf_path}) using mlx-audio version **{__version__}**.

        Refer to the [original model card](https://huggingface.co/{hf_path}) for more details on the model.

        ## Use with mlx-audio

        ```bash
        pip install -U mlx-audio
        ```

        ### CLI Example:
        ```bash
        {config.cli_example.format(repo=upload_repo)}
        ```

        ### Python Example:
        ```python\
        {config.python_example.format(repo=upload_repo)}
        ```
        """)

    return tags, content


def upload_to_hub(
    path: Path, upload_repo: str, hf_path: str, domain: Domain, model_card_path=None
):
    """Upload converted model to HuggingFace Hub."""
    from huggingface_hub import HfApi, ModelCard

    print(f"[INFO] Uploading to {upload_repo}")

    if model_card_path is not None:
        card = ModelCard.load(str(model_card_path))
    else:
        tags, readme_content = generate_readme_content(upload_repo, hf_path, domain)
        try:
            card = ModelCard.load(hf_path)
            card.data.tags = tags if card.data.tags is None else card.data.tags + tags
            card.data.library_name = "mlx-audio"
        except Exception:
            card = ModelCard("")
            card.data.tags = tags
            card.data.library_name = "mlx-audio"
        card.text = readme_content
    card.save(path / "README.md")

    api = HfApi()
    api.create_repo(repo_id=upload_repo, exist_ok=True)
    api.upload_folder(
        folder_path=str(path),
        repo_id=upload_repo,
        repo_type="model",
    )
    print(f"[INFO] Upload complete! See https://huggingface.co/{upload_repo}")


def build_quant_predicate(
    model, quant_predicate_name: Optional[str] = None, *, group_size: Optional[int] = 64
) -> Callable[[str, any], bool]:
    """Build a layer filter. Pass None when quantize_model checks mode defaults."""
    if quant_predicate_name and group_size is None:
        group_size = 64  # Mixed recipes select affine quantization.
    model_quant_predicate = getattr(model, "model_quant_predicate", lambda p, m: True)

    def base_requirements(path: str, module) -> bool:
        return (
            hasattr(module, "weight")
            and (group_size is None or module.weight.shape[-1] % group_size == 0)
            and hasattr(module, "to_quantized")
            and model_quant_predicate(path, module)
        )

    if not quant_predicate_name:
        return base_requirements

    from mlx_audio.lm.convert import mixed_quant_predicate_builder

    mixed_predicate = mixed_quant_predicate_builder(
        quant_predicate_name, model, group_size=group_size
    )
    return lambda p, m: base_requirements(p, m) and mixed_predicate(p, m)


def _custom_checkpoint_files(source: Path, model_keys: KeysView[str]) -> set[str]:
    """Find root checkpoints outside the standard model*.safetensors naming."""
    names = {p.name for p in source.glob("*.safetensors") if "tokenizer" not in p.name}
    consolidated = {name for name in names if name.startswith("consolidated")}
    if consolidated:
        return consolidated

    candidates = {name for name in names if not name.startswith("model")}
    if not candidates or len(names) == 1:
        return candidates

    # A checkpoint can sit alongside voice packs or other supporting tensors.
    # Read only the headers to find files that would overwrite model parameters.
    from safetensors import safe_open

    checkpoints = set()
    for name in candidates:
        with safe_open(source / name, framework="numpy") as tensors:
            if not model_keys.isdisjoint(tensors.keys()):
                checkpoints.add(name)
    return checkpoints


def copy_model_files(source: Path, dest: Path, skip: Optional[set[str]] = None):
    """Copy supporting files from source to destination, except root files in skip."""
    index_path = source / "model.safetensors.index.json"
    weight_shards = set(skip or ())
    if index_path.is_file():
        weight_shards.update(json.loads(index_path.read_text())["weight_map"].values())
    patterns = [
        "*.py",
        "*.json",
        "*.yaml",
        "*.tiktoken",
        "*.model",
        "*.txt",
        "*.jinja",
        "*.wav",
        "*.pt",
        "*.safetensors",
    ]

    for pattern in patterns:
        # Copy from root
        for file in glob.glob(str(source / pattern)):
            name = Path(file).name
            if (
                name in weight_shards
                or name == "model.safetensors.index.json"
                or (name.startswith("model") and name.endswith(".safetensors"))
            ):
                continue
            shutil.copy(file, dest)

        # Copy from subdirectories
        for file in glob.glob(str(source / "**" / pattern), recursive=True):
            rel_path = Path(file).relative_to(source)
            # Skip root-level files (already handled above)
            if len(rel_path.parts) <= 1:
                continue
            name = Path(file).name
            if str(rel_path) in weight_shards or name == "model.safetensors.index.json":
                continue
            dest_dir = dest / rel_path.parent
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(file, dest_dir)


def load_weights(model_path: Path) -> dict:
    """Load model weights from safetensors files."""
    weight_files = glob.glob(str(model_path / "*.safetensors"))

    if not weight_files:
        raise FileNotFoundError(f"No safetensors found in {model_path}")

    # Mistral-native repos (e.g. mistralai/Voxtral-*) ship BOTH
    # ``consolidated*.safetensors`` and HF-format shards in the same snapshot.
    # The two use different key schemas, so merging them yields garbage after
    # ``model.sanitize()``. Prefer the Mistral-native file when present — our
    # sanitize implementations target that layout.
    consolidated = [f for f in weight_files if Path(f).name.startswith("consolidated")]
    if consolidated:
        weight_files = consolidated

    weights = {}
    for wf in weight_files:
        if "tokenizer" in wf:
            continue
        weights.update(mx.load(wf))

    return weights


def convert(
    hf_path: str,
    mlx_path: str = "mlx_model",
    quantize: bool = False,
    q_group_size: Optional[int] = None,
    q_bits: Optional[int] = None,
    dtype: Optional[str] = None,
    upload_repo: Optional[str] = None,
    revision: Optional[str] = None,
    dequantize: bool = False,
    quant_predicate: Optional[str] = None,
    q_mode: str = "affine",
    model_domain: Optional[str] = None,
):
    """
    Convert a model from HuggingFace to MLX format.

    Automatically detects the model domain and handles conversion appropriately.

    Args:
        hf_path: Path to the Hugging Face model or repo ID.
        mlx_path: Path to save the MLX model.
        quantize: Whether to quantize the model.
        q_group_size: Group size for quantization. Uses mode defaults when None.
        q_bits: Bits per weight for quantization. Uses mode defaults when None.
        dtype: Data type for weights (float16, bfloat16, float32).
        upload_repo: Hugging Face repo to upload the converted model.
        revision: Model revision to download.
        dequantize: Whether to dequantize a quantized model.
        quant_predicate: Mixed-bit quantization recipe.
        q_mode: Quantization mode (affine, mxfp4, nvfp4, mxfp8).
        model_domain: Force model domain. Auto-detected if None.
    """
    from mlx_audio.lm.convert import (
        dequantize_model,
        quantize_model,
        save_config,
        save_model,
    )

    if quantize and dequantize:
        raise ValueError("Choose either quantize or dequantize, not both.")

    print(f"[INFO] Loading model from {hf_path}")
    model_path = get_model_path(hf_path, revision=revision)
    config = load_config(model_path)

    # Detect domain and model type
    if model_domain is None:
        domain = detect_model_domain(config, model_path)
    else:
        domain = Domain(model_domain)

    model_type = get_model_type(config, model_path, domain)
    print(f"\n[INFO] Model domain: {domain.name}, type: {model_type}")

    # Get model class and instantiate
    model_class = get_model_class(model_type, domain)
    prepare_config = getattr(model_class, "prepare_config", None)
    if prepare_config is not None:
        config = prepare_config(config, model_path)

    config_for_model = config
    if domain == Domain.TTS and model_type == "pocket_tts":
        config_for_model = {**config, "model_path": str(model_path)}
    model_config = (
        model_class.ModelConfig.from_dict(config_for_model)
        if hasattr(model_class, "ModelConfig")
        else config
    )

    # Handle model_path attribute if needed
    if hasattr(model_config, "model_path"):
        model_config.model_path = model_path

    # Load and process weights
    source_weight_loader = getattr(model_class, "load_source_weights", load_weights)
    weights = source_weight_loader(model_path)
    from mlx_audio.quantization.modelopt import prepare_modelopt_weights
    from mlx_audio.utils import apply_quantization

    weights = prepare_modelopt_weights(weights, config, model_path)
    model = model_class.Model(model_config)

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    apply_quantization(
        model, config, weights, getattr(model, "model_quant_predicate", None)
    )
    model.load_weights(list(weights.items()))
    weights = dict(tree_flatten(model.parameters()))

    mlx_path = Path(mlx_path)
    supporting_file_copier = getattr(model_class, "copy_supporting_files", None)
    if supporting_file_copier is None:
        skip = _custom_checkpoint_files(model_path, weights.keys())
        # Earlier conversions copied the source checkpoint alongside the output.
        # The loader merges both, so reject a conflict before changing any files.
        for name in skip:
            if (mlx_path / name).exists():
                raise FileExistsError(
                    f"{mlx_path / name} would conflict with the converted weights. "
                    "Choose a clean output directory with --mlx-path."
                )
        supporting_file_copier = partial(copy_model_files, skip=skip)

    # Convert dtype
    target_dtype = dtype or config.get("torch_dtype")
    if target_dtype and target_dtype in MODEL_CONVERSION_DTYPES:
        print(f"[INFO] Converting to {target_dtype}")
        mx_dtype = getattr(mx, target_dtype)
        cast_predicate = getattr(model, "cast_predicate", lambda key: True)
        weights = {
            k: (
                v.astype(mx_dtype)
                if mx.issubdtype(v.dtype, mx.floating)
                and not k.endswith(
                    (".weight_scale_2", ".weight_global_scale", ".pre_quant_scale")
                )
                and cast_predicate(k)
                else v
            )
            for k, v in weights.items()
        }
        model.load_weights(list(weights.items()))

    # Handle quantization/dequantization
    if quantize:
        final_predicate = build_quant_predicate(
            model, quant_predicate, group_size=q_group_size or None
        )
        model.load_weights(list(weights.items()))
        weights, config = quantize_model(
            model,
            config,
            q_group_size,
            q_bits,
            mode=q_mode,
            quant_predicate=final_predicate,
        )

    if dequantize:
        print("[INFO] Dequantizing")
        model = dequantize_model(model)
        weights = dict(tree_flatten(model.parameters()))
        config.pop("quantization", None)
        config.pop("quantization_config", None)

    # Create output directory and copy files
    mlx_path.mkdir(parents=True, exist_ok=True)
    supporting_file_copier(model_path, mlx_path)

    # Save model weights and config
    save_model(mlx_path, model, donate_model=True)
    config["model_type"] = model_type
    save_config(config, config_path=mlx_path / "config.json")
    write_model_card = getattr(model_class, "write_model_card", None)
    if write_model_card is not None:
        write_model_card(mlx_path, hf_path, upload_repo or str(mlx_path), config)

    print(f"[INFO] Conversion complete! Model saved to {mlx_path}")

    if upload_repo:
        upload_to_hub(
            mlx_path,
            upload_repo,
            hf_path,
            domain,
            model_card_path=mlx_path / "README.md" if write_model_card else None,
        )


def configure_parser() -> argparse.ArgumentParser:
    """Configure and return the argument parser."""
    parser = argparse.ArgumentParser(
        description="Convert a Hugging Face audio model to MLX format"
    )

    parser.add_argument(
        "--hf-path",
        type=str,
        required=True,
        help="Path to the Hugging Face model or repo ID.",
    )
    parser.add_argument(
        "--mlx-path",
        type=str,
        default="mlx_model",
        help="Path to save the MLX model.",
    )
    parser.add_argument(
        "-q",
        "--quantize",
        action="store_true",
        help="Generate a quantized model.",
    )
    parser.add_argument(
        "--q-group-size",
        type=int,
        default=None,
        help="Group size for quantization (mode default if omitted).",
    )
    parser.add_argument(
        "--q-bits",
        type=int,
        default=None,
        help="Bits per weight for quantization (mode default if omitted).",
    )
    parser.add_argument(
        "--q-mode",
        choices=QUANT_MODES,
        type=str,
        default="affine",
        help="Quantization mode.",
    )
    parser.add_argument(
        "--quant-predicate",
        choices=QUANT_RECIPES,
        type=str,
        help="Mixed-bit quantization recipe.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=MODEL_CONVERSION_DTYPES,
        default=None,
        help="Data type for weights.",
    )
    parser.add_argument(
        "--upload-repo",
        type=str,
        default=None,
        help="Hugging Face repo to upload the model to.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Model revision to download.",
    )
    parser.add_argument(
        "-d",
        "--dequantize",
        action="store_true",
        help="Dequantize a quantized model.",
    )
    parser.add_argument(
        "--model-domain",
        type=str,
        choices=[domain.value for domain in Domain],
        default=None,
        help="Force model domain (auto-detected if not specified).",
    )

    return parser


def main():
    parser = configure_parser()
    args = parser.parse_args()
    convert(**vars(args))


if __name__ == "__main__":
    main()
