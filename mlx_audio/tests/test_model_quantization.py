"""Compatibility of checkpoint quantization for models without a load hook."""

import mlx.nn as nn
import pytest

from mlx_audio.utils import apply_quantization


@pytest.mark.parametrize(
    "policy", [False, True, {"group_size": 64, "bits": 4, "mode": "affine"}]
)
def test_existing_model_predicate_is_used_without_load_hook(policy):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(64, 64, bias=False)

        def model_quant_predicate(self, path, module):
            return policy

    model = Model()
    apply_quantization(
        model,
        {"quantization": {"group_size": 64, "bits": 8}},
        {"layer.scales": None},
        model.model_quant_predicate,
    )

    if policy is False:
        assert isinstance(model.layer, nn.Linear)
    else:
        assert isinstance(model.layer, nn.QuantizedLinear)
        assert model.layer.bits == (policy["bits"] if isinstance(policy, dict) else 8)


@pytest.mark.parametrize(
    "mode,group_size,width,expected_group",
    [
        ("affine", 32, 96, 32),
        ("mxfp4", None, 96, 32),
        ("mxfp8", None, 96, 32),
        ("nvfp4", None, 80, 16),
        ("affine", None, 96, None),
    ],
)
def test_convert_respects_quantization_group_size(
    tmp_path, monkeypatch, mode, group_size, width, expected_group
):
    from types import SimpleNamespace

    import mlx.core as mx

    from mlx_audio import convert, utils

    class Model(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.proj = nn.Linear(width, 16, bias=False)

    monkeypatch.setattr(
        convert, "get_model_class", lambda *args: SimpleNamespace(Model=Model)
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text('{"model_type":"whisper"}')
    mx.save_safetensors(
        str(source / "model.safetensors"), {"proj.weight": mx.ones((16, width))}
    )
    out = tmp_path / "out"
    convert.convert(
        str(source),
        str(out),
        model_domain="stt",
        quantize=True,
        q_mode=mode,
        q_group_size=group_size,
    )
    weights = utils.load_weights(out)
    if expected_group is None:
        assert "proj.scales" not in weights
        return

    assert weights["proj.scales"].shape == (16, width // expected_group)
    model = Model({})
    apply_quantization(model, utils.load_config(out), weights)
    model.load_weights(list(weights.items()), strict=True)
    assert model.proj.group_size == expected_group
    assert model.proj.mode == mode


def test_reload_after_second_quantization_pass(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import mlx.core as mx

    from mlx_audio import convert, utils
    from mlx_audio.lm.convert import save_model

    class Model(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.up = nn.Linear(64, 96)
            self.down = nn.Linear(96, 16)

    monkeypatch.setattr(
        convert, "get_model_class", lambda *args: SimpleNamespace(Model=Model)
    )
    source = tmp_path / "source"
    partial = tmp_path / "partial"
    out = tmp_path / "out"
    save_model(source, Model({}))
    (source / "config.json").write_text('{"model_type":"whisper"}')
    convert.convert(str(source), str(partial), quantize=True, q_group_size=64)
    convert.convert(str(partial), str(out), quantize=True, q_group_size=32)

    config = utils.load_config(out)
    assert config["quantization"]["group_size"] == 64
    assert config["quantization"]["down"]["group_size"] == 32
    weights = utils.load_weights(out)
    model = Model(config)
    apply_quantization(model, config, weights)
    model.load_weights(list(weights.items()), strict=True)
    assert model.up.group_size == 64
    assert model.down.group_size == 32
    output = model.down(model.up(mx.ones((1, 64))))
    assert mx.all(mx.isfinite(output)).item()


def test_mixed_recipe_keeps_the_requested_group_size():
    from mlx_audio.convert import build_quant_predicate

    model = nn.Module()
    block = nn.Module()
    block.down_proj = nn.Linear(96, 16)
    model.layers = [block]
    path = "layers.0.down_proj"
    assert not build_quant_predicate(model)(path, block.down_proj)
    predicate = build_quant_predicate(model, "mixed_4_6", group_size=32)
    assert predicate(path, block.down_proj)["group_size"] == 32
