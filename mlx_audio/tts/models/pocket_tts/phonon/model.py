"""MLX graph for the small English Phonon checkpoints."""

import mlx.core as mx

from . import kernels as k
from .quantized import Packed

# Shared by the configuration checks, weight validation and graph construction.
_FLOW_LAYERS = 6
_FLOW_DEPTH = 4
_FLOW_DIM = 192
_CODEC_LAYERS = 12
_UPSAMPLE_RATIOS = (6, 5, 4)


def supported_layout(model) -> tuple[int, int] | None:
    """Return the transformer width and feed-forward width for supported models."""
    lm, mimi = model.config.flow_lm, model.config.mimi
    voice = model.flow_lm.voice_name
    transformer = lm.transformer
    width = transformer.d_model
    if (
        lm.flow_type == "lsd"
        and width == 256
        and voice is not None
        and len(voice.names) == 9
    ):
        ff_dim = 480
    elif lm.flow_type == "drifting" and width in (256, 384) and voice is None:
        ff_dim = 4 * width
    else:
        return None

    if not (
        model.flow_lm._conditioning_embedding is not None
        and lm.ldim == 32
        and lm.flow.dim == _FLOW_DIM
        and lm.flow.depth == _FLOW_DEPTH
        and transformer.hidden_scale * width == ff_dim
        and transformer.gelu == "erf"
        and transformer.num_heads * 64 == width
        and transformer.num_layers == _FLOW_LAYERS
        and transformer.max_period == 10000
    ):
        return None
    if not (
        mimi.transformer.num_heads == 2
        and mimi.transformer.num_layers == _CODEC_LAYERS
        and mimi.transformer.context == 250
        and mimi.transformer.max_period == 10000
        and mimi.gelu == "erf"
        and mimi.sample_rate == 24000
        and mimi.frame_rate == 12.5
        and tuple(mimi.seanet.ratios) == _UPSAMPLE_RATIOS
        and mimi.seanet.n_residual_layers == 1
        and mimi.seanet.pad_mode == "constant"
    ):
        return None
    return width, ff_dim


def check_weights(weights, width, ff_dim):
    """Check all weights before preparing the specialized MLX kernels."""

    def check(key, *shape):
        value = weights.get(key)
        if (
            value is None
            or value.shape != shape
            or (
                not isinstance(value, Packed)
                and value.dtype not in (mx.bfloat16, mx.float16, mx.float32)
            )
        ):
            raise ValueError(f"Invalid Phonon shape or dtype for {key}.")

    def linear(key, out, *dims, bias=False):
        check(key + ".weight", out, *dims)
        if bias:
            check(key + ".bias", out)

    def norm(key, d):
        linear(key, d, bias=True)

    for codec in (False, True):
        prefix, d, f, layers = (
            ("mimi.decoder_transformer.transformer", 128, 384, _CODEC_LAYERS)
            if codec
            else ("flow_lm.transformer", width, ff_dim, _FLOW_LAYERS)
        )
        for i in range(layers):
            name = f"{prefix}.layers.{i}."
            linear(name + "self_attn.in_proj", 3 * d, d)
            linear(name + "self_attn.out_proj", d, d)
            norm(name + "norm1", d)
            norm(name + "norm2", d)
            if codec:
                for j in (1, 2):
                    check(name + f"layer_scale_{j}.scale", d)
                name += "gating."
            linear(name + "linear1", f, d)
            linear(name + "linear2", d, f)
    for field in ("bos_emb", "emb_std", "emb_mean"):
        check("flow_lm." + field, 32)
    linear("flow_lm.input_linear", width, 32)
    linear("flow_lm.out_eos", 1, width, bias=True)
    norm("flow_lm.out_norm", width)
    dim = _FLOW_DIM
    f = "flow_lm.flow_net."
    linear(f + "input_proj", dim, 32, bias=True)
    linear(f + "cond_embed", dim, width, bias=True)
    for i in range(_FLOW_DEPTH):
        b = f + f"res_blocks.{i}."
        norm(b + "in_ln", dim)
        linear(b + "adaLN_modulation.1", 3 * dim, dim, bias=True)
        for j in (0, 2):
            linear(b + f"mlp.{j}", dim, dim, bias=True)
    linear(f + "final_layer.adaLN_modulation.1", 2 * dim, dim, bias=True)
    linear(f + "final_layer.linear", 32, dim, bias=True)
    linear("mimi.quantizer.output_proj", 512, 1, 32)
    linear("mimi.upsample.convtr.convtr.convtr", 512, 32, 1)
    linear("mimi.decoder_transformer.input_proj", 128, 512)
    d = "mimi.decoder."
    linear(d + "init_conv1d.conv.conv", 256, 3, 128, bias=True)
    for i, phase in enumerate(_UPSAMPLE_RATIOS):
        n = 128 >> i
        block = d + f"layers.{i}."
        linear(block + "upsample.convtr.convtr", n, 2 * phase, 2 * n, bias=True)
        linear(block + "residuals.0.block.0.conv.conv", n // 2, 3, n, bias=True)
        linear(block + "residuals.0.block.1.conv.conv", n, 1, n // 2, bias=True)
    linear(d + "final_conv1d.conv.conv", 1, 3, 32, bias=True)


class Layer:
    def __init__(self, w, name, codec=False):
        self.norms = [
            mx.concatenate(
                [w[name + f".norm{i}.{part}"] for part in ("weight", "bias")]
            )
            for i in (1, 2)
        ]
        base = name + (".gating" if codec else "")
        self.weights = (
            w[name + ".self_attn.in_proj.weight"],
            w[name + ".self_attn.out_proj.weight"],
            w[base + ".linear1.weight"],
            w[base + ".linear2.weight"],
        )
        self.scales = [
            w[name + f".layer_scale_{i}.scale"] if codec else None for i in (1, 2)
        ]
        mx.async_eval(*self.norms)
        if codec:
            # Materialize before tracing either of the two streaming graphs.
            for proj in self.weights:
                if isinstance(proj, Packed):
                    mx.async_eval(proj.decoder_buffer)
        else:
            q, o, f, g = self.weights
            self.q = k.Linear(q, norm=mx.split(self.norms[0], 2))
            self.o = k.Linear(o)
            self.f = k.Linear(f, norm=mx.split(self.norms[1], 2), activation=1)
            self.g = k.Linear(g)

    def decode(self, x, cache, ctl):
        att, kv = k.step(self.q(x, ctl), cache, ctl)
        x = self.o(att, ctl, skip=x)
        return self.g(self.f(x, ctl), ctl, skip=x), kv

    def batch(self, x, ctl, cache, *, initial=False):
        q, o, f, g = self.weights
        if initial and not isinstance(q, Packed):
            att, kv = k.initial_attention(x, q, self.norms[0])
        else:
            qkv = k.matrix(k.normalize(x, self.norms[0]), q)[0]
            att, kv = k.window(qkv, cache, ctl)
        if not any(isinstance(w, Packed) for w in (o, f, g)):
            return k.codec_ffn(x, att, o, f, g, self.norms[1], self.scales), kv
        x = k.matrix(att, o, skip=x, scale=self.scales[0])[0]
        h = k.matrix(k.normalize(x, self.norms[1]), f, act=1)[0]
        return k.matrix(h, g, skip=x, scale=self.scales[1])[0], kv


class Flow:
    def __init__(self, model, w):
        def linear(key, **kw):
            return k.Linear(w[key + ".weight"], w.get(key + ".bias"), **kw)

        def norm(key):
            return [w[key + ".weight"], w[key + ".bias"]]

        self.bos = w["flow_lm.bos_emb"]
        self.stats = mx.concatenate([w["flow_lm.emb_std"], w["flow_lm.emb_mean"]])
        self.input = linear("flow_lm.input_linear")
        self.layers = [
            Layer(w, f"flow_lm.transformer.layers.{i}") for i in range(_FLOW_LAYERS)
        ]
        f = "flow_lm.flow_net."
        # Only the one-step LSD head conditions on the endpoints and adds
        # its prediction to the input noise. Drifting predicts the latent.
        self.direct = model.flow_lm.flow_type == "drifting"
        bias = w[f + "cond_embed.bias"]
        if not self.direct:
            emb = model.flow_lm.flow_net.time_embed
            time = (emb[0](mx.zeros((1, 1))) + emb[1](mx.ones((1, 1)))) / 2
            bias = bias + time[0]
        self.condition = k.join_linear(
            [w[f + "cond_embed.weight"], w["flow_lm.out_eos.weight"]],
            [bias, w["flow_lm.out_eos.bias"]],
            norm=norm("flow_lm.out_norm"),
            activation=2,
        )
        blocks = [f + f"res_blocks.{i}" for i in range(_FLOW_DEPTH)]
        mods = [b + ".adaLN_modulation.1" for b in blocks + [f + "final_layer"]]
        self.ada = k.join_linear(
            [w[m + ".weight"] for m in mods], [w[m + ".bias"] for m in mods]
        )
        self.noise = linear(f + "input_proj")
        self.blocks = [
            (
                linear(b + ".mlp.0", norm=norm(b + ".in_ln"), activation=2),
                linear(b + ".mlp.2"),
            )
            for b in blocks
        ]
        self.final = linear(
            f + "final_layer.linear",
            norm=(mx.ones((_FLOW_DIM,)), mx.zeros((_FLOW_DIM,))),
        )
        mx.eval(self.stats)

    def step(self, cond, noise, ctl, raw, caches):
        x = self.input(raw, ctl, skip=cond)
        updated = []
        for layer, cache in zip(self.layers, caches):
            x, new = layer.decode(x, cache, ctl)
            updated.append(new)
        y = self.condition(x, ctl)
        ada = self.ada(y, ctl)
        h = self.noise(noise, ctl, noise=True)
        for i, (first, last) in enumerate(self.blocks):
            mid = first(h, ctl, mod=ada, offset=3 * i * _FLOW_DIM)
            h = last(mid, ctl, skip=h, mod=ada, offset=(3 * i + 2) * _FLOW_DIM)
        delta = self.final(h, ctl, mod=ada, offset=3 * _FLOW_DEPTH * _FLOW_DIM)
        raw, latent, ctl = k.emit(delta, noise, y, self.stats, ctl, direct=self.direct)
        return ctl, raw, latent, updated


class Codec:
    def __init__(self, w):
        # Fuse the linear quantizer, overlapping upsampler and input projection.
        q = w["mimi.quantizer.output_proj.weight"][:, 0, :]
        up = w["mimi.upsample.convtr.convtr.convtr.weight"][:, :, 0].T
        proj = w["mimi.decoder_transformer.input_proj.weight"]
        basis = up[:, :, None] * q
        if isinstance(proj, Packed):
            taps = proj.matmul(basis.transpose(0, 2, 1).reshape(-1, 512))
            taps = taps.reshape(32, 32, 128).transpose(0, 2, 1)
        else:
            taps = proj @ basis
        self.taps = mx.contiguous(mx.concatenate([taps[16:], taps[:16]], axis=2))
        self.layers = [
            Layer(w, f"mimi.decoder_transformer.transformer.layers.{i}", True)
            for i in range(_CODEC_LAYERS)
        ]

        def conv(name):
            v = w[name + ".weight"]
            return mx.contiguous(v.reshape(v.shape[0], -1)), w[name + ".bias"]

        prefix = "mimi.decoder."
        self.initial = conv(prefix + "init_conv1d.conv.conv")
        self.stages = []
        for i, phase in enumerate(_UPSAMPLE_RATIOS):
            name = prefix + f"layers.{i}."
            key = name + "upsample.convtr.convtr"
            weight = w[key + ".weight"]
            phases = mx.contiguous(
                mx.concatenate(
                    [weight[:, phase:], weight[:, :phase]], axis=2
                ).transpose(1, 0, 2)
            )
            self.stages.append(
                (
                    (phases, w[key + ".bias"]),
                    conv(name + "residuals.0.block.0.conv.conv"),
                    conv(name + "residuals.0.block.1.conv.conv"),
                )
            )
        weight, bias = conv(prefix + "final_conv1d.conv.conv")
        self.final = mx.concatenate([weight.reshape(-1), bias])
        self.empty = [mx.zeros((256, 256))] * _CODEC_LAYERS + [
            mx.zeros(shape)
            for shape in (
                (2, 128),
                (1, 256),
                (2, 128),
                (1, 128),
                (2, 64),
                (1, 64),
                (2, 32),
                (2, 32),
            )
        ]
        mx.eval(self.taps, self.initial, self.stages, self.final, self.empty)

    def decode(self, latents, ctl, state, *, initial=False):
        x = k.upsample(latents, self.taps)
        # Keep the flat MLX trace inputs, with one attention cache per layer
        # and two convolution histories per upsampling stage.
        attention = state[: len(self.layers)]
        prev, initial_history, *stages = state[len(self.layers) :]
        updated = []
        for layer, cache in zip(self.layers, attention, strict=True):
            x, kv = layer.batch(x, ctl, cache=cache, initial=initial)
            updated.append(kv)

        # The first convolution consumes the transformer output. Subsequent
        # convolutions write the next layer's history directly into the
        # leading rows, avoiding a concatenation of each full activation.
        updated.append(x[..., -prev.shape[-2] :, :])

        def conv(x, layer, history=None, **kw):
            w, b = layer
            outputs = k.matrix(x, w, bias=b, act=2, history=history, **kw)
            if history is not None:
                updated.append(outputs[0][..., -history.shape[-2] :, :])
            return outputs

        x = conv(mx.concatenate([prev, x], axis=-2), self.initial, initial_history)[0]
        for (up, first, last), up_history, residual_history in zip(
            self.stages, stages[::2], stages[1::2], strict=True
        ):
            x, residual = conv(x, up, up_history, keep=True)
            x = conv(x, first)[0]
            x = conv(x, last, residual_history, skip=residual)[0]
        return k.waveform(x, self.final), updated
