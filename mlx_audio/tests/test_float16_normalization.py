import mlx.core as mx
import pytest

from mlx_audio.codec.models.descript.nn.quantize import normalize as descript_normalize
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
@pytest.mark.parametrize("dtype, tol", [(mx.float16, 1e-2), (mx.float32, 1e-6)])
def test_normalization(normalize, scale, dtype, tol):
    x = mx.array([[0.0, 0.0], [1e-5, 0.0], [300.0, 400.0]], dtype=dtype)
    expected = mx.array([[0.0, 0.0], [1.0, 0.0], [0.6, 0.8]], dtype=mx.float32) * scale

    out = normalize(x)

    assert out.dtype == x.dtype
    assert mx.all(mx.isfinite(out)).item()
    assert mx.allclose(out, expected, atol=tol, rtol=tol).item()
