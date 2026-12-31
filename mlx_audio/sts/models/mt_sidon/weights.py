"""Adapt the public PyTorch-layout safetensors using MLX only."""

import re
import zlib

import mlx.core as mx
from mlx import nn

from mlx_audio.sts.models.dialogue_sidon.encoder import Encoder
from mlx_audio.sts.models.dialogue_sidon.frontend import extract_features


def _encoder_weights(weights, prefix):
    for name, value in weights.items():
        if name.startswith(prefix):
            name = name[len(prefix) :].removeprefix("encoder.")
            if name != "masked_spec_embed":
                yield name, value.transpose(0, 2, 1) if value.ndim == 3 else value


def _silence_latent(config, weights):
    # The frozen target encoder is only used to fill gaps on long recordings.
    # Reduce it to the one required vector when importing the source checkpoint.
    encoder = Encoder(config.vae_encoder)
    encoder.load_weights(list(_encoder_weights(weights, "vae.ssl_model.")), strict=True)
    bottleneck = nn.Sequential(
        nn.Linear(config.vae_encoder.hidden_size, config.bottleneck_dim),
        nn.ReLU(),
        nn.Linear(config.bottleneck_dim, 2 * config.latent_dim),
    )
    prefix = "vae.bottleneck.encoder."
    bottleneck.load_weights(
        [
            ("layers." + k[len(prefix) :], v)
            for k, v in weights.items()
            if k.startswith(prefix)
        ],
        strict=True,
    )
    features, _ = extract_features(mx.zeros((160000 + 320,)))
    mu, logvar = mx.split(bottleneck(encoder(features))[0], 2, axis=-1)
    seed = zlib.crc32(b"silence:10")
    z = mu + mx.exp(logvar * 0.5) * mx.random.normal(mu.shape, key=mx.random.key(seed))
    z = (z - weights["vae.mean"]) * mx.rsqrt(weights["vae.var"] + 1e-5)
    margin = z.shape[0] // 10
    result = z[margin:-margin].mean(axis=0)
    mx.eval(result)
    return result


def import_weights(weights, config):
    if not weights["vae.stats_ready"].item():
        raise ValueError("MT-Sidon requires initialized SSL-VAE latent statistics")
    output = {
        "latent_mean": weights["vae.mean"],
        "latent_std": mx.sqrt(weights["vae.var"] + 1e-5),
        "silence_latent": _silence_latent(config, weights),
    }
    output.update(
        ("encoder." + k, v) for k, v in _encoder_weights(weights, "conditioner.")
    )
    for name, value in weights.items():
        if name.startswith(("kernels.", "readout.")):
            name = re.sub(
                r"\.(target|background|head)\.(\d+)\.", r".\1.layers.\2.", name
            )
            # Dropout occupies index 2 of the source speaker kernels.
            output[name.replace(".layers.3.", ".layers.2.")] = value
        elif name.startswith("vae.decoder."):
            if name.endswith(".weight_g"):
                continue
            if name.endswith(".weight_v"):
                # PyTorch normalizes along all but the first axis, including
                # for transposed convolutions whose first axis is the input.
                gain = weights[name.removesuffix("_v") + "_g"]
                value = value * (
                    gain * mx.rsqrt(mx.sum(value**2, axis=(1, 2), keepdims=True))
                )
                transpose = re.fullmatch(
                    r"vae\.decoder\.model\.\d+\.block\.1\.weight_v", name
                )
                value = (
                    value.transpose(1, 2, 0) if transpose else value.transpose(0, 2, 1)
                )
                name = name.removesuffix("_v")
            elif name.endswith(".alpha"):
                value = value.reshape(-1)
            output[name.removeprefix("vae.")] = value
    return output
