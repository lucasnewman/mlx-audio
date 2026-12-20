import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mlx_audio.stt.models.wav2vec import Model, ModelConfig


@pytest.fixture
def config():
    return ModelConfig(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        num_feat_extract_layers=2,
        conv_dim=(4, 8),
        conv_stride=(2, 2),
        conv_kernel=(3, 4),
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
    )


@pytest.mark.parametrize("prefix", ["", "wav2vec2."])
def test_sanitize_round_trip(config, prefix):
    native = dict(tree_flatten(Model(config).parameters()))
    weights = {
        prefix + key: value.swapaxes(1, 2) if value.ndim == 3 else value
        for key, value in native.items()
    }
    for _ in range(2):
        model = Model(config)
        sanitized = model.sanitize(weights)
        model.load_weights(list(sanitized.items()), strict=True)
        weights = dict(tree_flatten(model.parameters()))
        for key, value in native.items():
            assert mx.array_equal(weights[key], value).item(), key


@pytest.mark.parametrize(
    "source_key",
    [
        "wav2vec2.encoder.pos_conv_embed.conv.weight_v",
        "encoder.pos_conv_embed.conv.parametrizations.weight.original1",
    ],
)
def test_sanitize_square_conv(config, source_key):
    model = Model(config)
    key = "encoder.pos_conv_embed.conv.weight_v"
    value = mx.arange(128).reshape(8, 4, 4)
    converted = model.sanitize({source_key: value.swapaxes(1, 2)})
    assert mx.array_equal(converted[key], value).item()
    assert mx.array_equal(model.sanitize(converted)[key], value).item()
