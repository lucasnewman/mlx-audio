import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mlx_audio.codec.models.dacvae import DACVAE, DACVAEConfig
from mlx_audio.codec.models.dacvae.codec import Decoder
from mlx_audio.tts.models.tada.codec import DACDecoder as TADADecoder


def test_legacy_config_strictly_loads_watermarked_decoder():
    config = DACVAEConfig(latent_dim=8, decoder_dim=32, decoder_rates=[2, 2])
    legacy = Decoder(config.latent_dim, config.decoder_dim, config.decoder_rates)
    decoder = config.build_decoder()
    decoder.load_weights(tree_flatten(legacy.parameters()), strict=True)
    x = mx.random.normal((1, 3, 8), key=mx.random.key(1))
    assert mx.array_equal(
        decoder.decode(x), legacy.decode_with_watermark(legacy(x))
    ).item()


def test_five_stage_plain_decoder_loads_tada_layout():
    rates = [8, 5, 4, 3, 2]
    tada = TADADecoder(d_model=1, strides=rates, d_latent=4)
    config = DACVAEConfig(
        latent_dim=4, decoder_dim=32, decoder_rates=rates, decoder_type="plain"
    )
    decoder = config.build_decoder()
    decoder.load_weights(tree_flatten(tada.parameters()), strict=True)
    x = mx.random.normal((1, 3, 4), key=mx.random.key(2))
    y = decoder.decode(x)
    assert y.shape == (1, 3 * 960, 1)
    assert mx.allclose(y, tada(x), atol=1e-5).item()


def test_plain_dacvae_chunking_uses_decoder_hop():
    config = DACVAEConfig(
        encoder_dim=8,
        encoder_rates=[2, 2],
        codebook_dim=4,
        latent_dim=8,
        decoder_dim=16,
        decoder_rates=[3, 2],
        decoder_type="plain",
    )
    codec = DACVAE(config)
    x = mx.random.normal((1, 4, 12), key=mx.random.key(3))
    full = codec.decode(x)
    chunked = codec.decode(x, chunk_size=8)
    streamed = mx.concatenate(
        [y for y, _ in codec.decode_streaming(x, chunk_size=8)], axis=1
    )
    assert full.shape == chunked.shape == streamed.shape == (1, 12 * 6, 1)
    assert mx.allclose(streamed, chunked).item()


def test_unknown_decoder_type_is_rejected():
    with pytest.raises(ValueError, match="decoder_type"):
        DACVAEConfig(decoder_type="other").build_decoder()
