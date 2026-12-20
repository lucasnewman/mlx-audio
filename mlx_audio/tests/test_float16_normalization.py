from functools import partial

import mlx.core as mx
import pytest

from mlx_audio.codec.models.descript.nn.quantize import (
    VectorQuantize as DescriptVectorQuantize,
)
from mlx_audio.codec.models.descript.nn.quantize import normalize as descript_normalize
from mlx_audio.codec.models.snac.vq import VectorQuantize as SnacVectorQuantize
from mlx_audio.codec.models.snac.vq import normalize as snac_normalize
from mlx_audio.sts.models.mel_roformer.model import RMSNorm as MelRoFormerRMSNorm
from mlx_audio.tts.models.spark.modules.residual import FactorizedVectorQuantize
from mlx_audio.tts.models.spark.modules.speaker.perceiver_encoder import (
    RMSNorm as SparkRMSNorm,
)


@pytest.mark.parametrize(
    "normalize, scale",
    [
        pytest.param(descript_normalize, 1, id="descript"),
        pytest.param(snac_normalize, 1, id="snac"),
        pytest.param(
            FactorizedVectorQuantize(2, 2, 2, 0.25).normalize, 1, id="spark-vq"
        ),
        pytest.param(SparkRMSNorm(2), 2**0.5, id="spark-rmsnorm"),
        pytest.param(MelRoFormerRMSNorm(2), 2**0.5, id="mel-roformer"),
    ],
)
@pytest.mark.parametrize(
    "dtype, tol", [(mx.float16, 1e-2), (mx.bfloat16, 1e-2), (mx.float32, 1e-6)]
)
def test_normalization(normalize, scale, dtype, tol):
    x = mx.array([[0.0, 0.0], [1e-5, 0.0], [300.0, 400.0]], dtype=dtype)
    expected = mx.array([[0.0, 0.0], [1.0, 0.0], [0.6, 0.8]], dtype=mx.float32) * scale

    out = normalize(x)

    assert out.dtype == x.dtype
    assert mx.all(mx.isfinite(out)).item()
    assert mx.allclose(out, expected, atol=tol, rtol=tol).item()


@pytest.mark.parametrize(
    "quantizer",
    [
        DescriptVectorQuantize,
        SnacVectorQuantize,
        partial(FactorizedVectorQuantize, commitment=0.25),
    ],
    ids=["descript", "snac", "spark"],
)
def test_integer_latents_select_nearest_code(quantizer):
    vq = quantizer(input_dim=2, codebook_size=2, codebook_dim=2)
    vq.codebook.weight = mx.eye(2)
    latents = mx.array([[[3, 4], [4, 3]]], dtype=mx.int16)

    indices = vq.decode_latents(latents)[1]

    assert indices.tolist() == [[1, 0]]


@pytest.mark.parametrize(
    "norm", [SparkRMSNorm, MelRoFormerRMSNorm], ids=["spark", "mel-roformer"]
)
def test_integer_rmsnorm_preserves_fractional_values(norm):
    layer = norm(2)
    x = mx.array([[3, 4]], dtype=mx.int16)
    out = layer(x)

    assert out.dtype == mx.float32
    assert mx.allclose(out, mx.array([[0.6, 0.8]]) * 2**0.5).item()
