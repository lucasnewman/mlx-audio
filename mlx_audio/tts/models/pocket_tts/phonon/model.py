"""MLX graph for the small English Phonon checkpoints."""

import mlx.core as mx

from . import kernels as k
from .quantized import Packed


def check_layout(weights, width, ff_dim):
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
            ("mimi.decoder_transformer.transformer", 128, 384, 12)
            if codec
            else ("flow_lm.transformer", width, ff_dim, 6)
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
    f = "flow_lm.flow_net."
    linear(f + "input_proj", 192, 32, bias=True)
    linear(f + "cond_embed", 192, width, bias=True)
    for i in range(4):
        b = f + f"res_blocks.{i}."
        norm(b + "in_ln", 192)
        linear(b + "adaLN_modulation.1", 576, 192, bias=True)
        for j in (0, 2):
            linear(b + f"mlp.{j}", 192, 192, bias=True)
    linear(f + "final_layer.adaLN_modulation.1", 384, 192, bias=True)
    linear(f + "final_layer.linear", 32, 192, bias=True)
    linear("mimi.quantizer.output_proj", 512, 1, 32)
    linear("mimi.upsample.convtr.convtr.convtr", 512, 32, 1)
    linear("mimi.decoder_transformer.input_proj", 128, 512)
    d = "mimi.decoder."
    linear(d + "init_conv1d.conv.conv", 256, 3, 128, bias=True)
    for i, phase in enumerate((6, 5, 4)):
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
        self.layers = [Layer(w, f"flow_lm.transformer.layers.{i}") for i in range(6)]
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
        blocks = [f + f"res_blocks.{i}" for i in range(4)]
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
            f + "final_layer.linear", norm=(mx.ones((192,)), mx.zeros((192,)))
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
            mid = first(h, ctl, mod=ada, offset=i * 576)
            h = last(mid, ctl, skip=h, mod=ada, offset=i * 576 + 384)
        delta = self.final(h, ctl, mod=ada, offset=4 * 576)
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
            for i in range(12)
        ]

        def conv(name):
            v = w[name + ".weight"]
            return mx.contiguous(v.reshape(v.shape[0], -1)), w[name + ".bias"]

        prefix = "mimi.decoder."
        self.initial = conv(prefix + "init_conv1d.conv.conv")
        self.stages = []
        for i, phase in enumerate((6, 5, 4)):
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
        self.empty = [mx.zeros((256, 256))] * 12 + [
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
        update = []
        for i, layer in enumerate(self.layers):
            x, kv = layer.batch(x, ctl, cache=state[i], initial=initial)
            update.append(kv)

        # The first convolution consumes the transformer output. Subsequent
        # convolutions write the next layer's history directly into the
        # leading rows, avoiding a concatenation of each full activation.
        prev = state[len(update)]
        update.append(x[..., -prev.shape[-2] :, :])

        def conv(x, layer, *, save_context=True, **kw):
            w, b = layer
            history = state[len(update)] if save_context else None
            outputs = k.matrix(x, w, bias=b, act=2, history=history, **kw)
            if history is not None:
                update.append(outputs[0][..., -history.shape[-2] :, :])
            return outputs

        x = conv(mx.concatenate([prev, x], axis=-2), self.initial)[0]
        for up, first, last in self.stages:
            x, residual = conv(x, up, keep=True)
            x = conv(x, first, save_context=False)[0]
            x = conv(x, last, skip=residual)[0]
        return k.waveform(x, self.final), update
