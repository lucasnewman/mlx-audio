from functools import partial
from typing import Callable

import mlx.core as mx
import mlx.nn as nn

from .conditioners import LUTConditioner
from .config import FlowLMConfig
from .mlp import SimpleMLPAdaLN
from .transformer import BlockCache, StreamingTransformer

FlowNet2 = Callable[[mx.array, mx.array, mx.array], mx.array]


def lsd_decode(v_t: FlowNet2, x_0: mx.array, num_steps: int = 1) -> mx.array:
    current = x_0
    for i in range(num_steps):
        s = i / num_steps
        t = (i + 1) / num_steps
        shape = x_0[..., :1].shape
        s_t = mx.full(shape, s, dtype=x_0.dtype)
        t_t = mx.full(shape, t, dtype=x_0.dtype)
        flow_dir = v_t(s_t, t_t, current)
        current = current + flow_dir / num_steps
    return current


class FlowLMModel(nn.Module):
    def __init__(
        self,
        conditioner: LUTConditioner,
        flow_net: SimpleMLPAdaLN,
        transformer: StreamingTransformer,
        dim: int = 128,
        ldim: int = 64,
        dtype=None,
        flow_type: str = "lsd",
    ):
        super().__init__()
        self.conditioner = conditioner
        self.ldim = ldim
        self.dim = dim

        self.flow_net = flow_net
        self.flow_type = flow_type
        self.emb_std = mx.ones((ldim,), dtype=dtype or mx.float32)
        self.emb_mean = mx.zeros((ldim,), dtype=dtype or mx.float32)
        self.bos_emb = mx.random.normal((ldim,), dtype=dtype or mx.float32)

        self.input_linear = nn.Linear(self.ldim, dim, bias=False)
        self.transformer = transformer
        self.out_norm = nn.LayerNorm(dim, eps=1e-5)
        self.out_eos = nn.Linear(dim, 1)
        self.num_speakers = None
        self.duration_delta = None
        self.voice_name = None
        self._conditioning_embedding = None

    def cache_conditioning(self):
        """Materialize the default single-speaker and zero-duration conditions."""
        embedding = (
            self.num_speakers(mx.array([1], dtype=mx.int32))
            if self.num_speakers is not None
            else None
        )
        if self.duration_delta is not None:
            duration = self.duration_delta(mx.array([0.0]))
            embedding = duration if embedding is None else embedding + duration
        self._conditioning_embedding = embedding
        if embedding is not None:
            mx.eval(embedding)

    def make_cache(self):
        return self.transformer.make_cache()

    def backbone(
        self, input_: mx.array, text_embeddings: mx.array, sequence: mx.array, cache
    ) -> mx.array:
        if self.num_speakers is not None or self.duration_delta is not None:
            # Also support freshly constructed models used without load_weights.
            if self._conditioning_embedding is None:
                self.cache_conditioning()
            input_ = input_ + self._conditioning_embedding
        if text_embeddings.shape[1]:
            input_ = mx.concatenate([text_embeddings, input_], axis=1)
        transformer_out = self.transformer(input_, cache)
        if self.out_norm is not None:
            transformer_out = self.out_norm(transformer_out)
        return transformer_out[:, -sequence.shape[1] :]

    def __call__(
        self,
        sequence: mx.array,
        text_embeddings: mx.array,
        cache,
        lsd_decode_steps: int,
        temp: float,
        noise_clamp: float | None,
        eos_threshold: float,
        voice_embedding: mx.array | None = None,
        noise_key: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        return self._sample(
            sequence,
            text_embeddings,
            cache,
            lsd_decode_steps,
            temp**0.5,
            noise_clamp,
            eos_threshold,
            voice_embedding,
            noise_key,
        )

    def _sample(
        self,
        sequence: mx.array,
        text_embeddings: mx.array,
        cache,
        lsd_decode_steps: int,
        std: float | mx.array,
        noise_clamp: float | mx.array | None,
        eos_threshold: float | mx.array,
        voice_embedding: mx.array | None,
        noise_key: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        bos = self.bos_emb[None, None, :]
        sequence = mx.where(mx.isnan(sequence), bos, sequence)
        input_ = self.input_linear(sequence)
        if voice_embedding is not None:
            input_ = input_ + voice_embedding
        transformer_out = self.backbone(input_, text_embeddings, sequence, cache)
        transformer_out = transformer_out.astype(mx.float32)
        if lsd_decode_steps <= 0:
            raise ValueError("lsd_decode_steps must be > 0 for generation.")

        transformer_out = transformer_out[:, -1]
        out_eos = self.out_eos(transformer_out) > eos_threshold

        noise_shape = transformer_out.shape[:-1] + (self.ldim,)
        noise = (
            mx.random.normal(
                shape=noise_shape, dtype=transformer_out.dtype, key=noise_key
            )
            * std
        )
        if noise_clamp is not None:
            noise = mx.clip(noise, -noise_clamp, noise_clamp)
        if self.flow_type == "drifting":
            # This head predicts the latent directly from the backbone and noise.
            return self.flow_net(transformer_out, None, None, noise), out_eos
        conditioned_flow = partial(self.flow_net, transformer_out)
        return lsd_decode(conditioned_flow, noise, lsd_decode_steps), out_eos

    def sample_block(
        self,
        prev: mx.array,
        kv: list[tuple[mx.array, mx.array]],
        pos: mx.array,
        voice: mx.array | None,
        key: mx.array,
        steps: int,
        std: mx.array,
        clamp: mx.array | None,
        threshold: mx.array,
        count: int,
    ) -> tuple[mx.array, mx.array, list[tuple[mx.array, mx.array]]]:
        """Run dependent flow steps without a host read between predictions."""
        empty = mx.zeros((1, 0, self.dim))
        caches = [BlockCache(k, v) for k, v in kv]
        slots = mx.arange(kv[0][0].shape[2])
        flags, latents = [], []
        for i in range(count):
            offset = pos + i
            mask = slots <= offset
            for cache in caches:
                cache.offset, cache.mask = offset, mask
            # Match MLX's per-call split so batching preserves the noise
            # sequence used by the one-frame sampler.
            key, subkey = mx.random.split(key)
            x, stop = self._sample(
                sequence=prev,
                text_embeddings=empty,
                cache=caches,
                lsd_decode_steps=steps,
                std=std,
                noise_clamp=clamp,
                eos_threshold=threshold,
                voice_embedding=voice,
                noise_key=subkey,
            )
            prev = x[:, None, :]
            latents.append(prev)
            flags.append(stop)
        return (
            mx.concatenate(latents, axis=1),
            mx.concatenate(flags, axis=0).reshape(-1),
            [(c.keys, c.values) for c in caches],
        )

    @classmethod
    def from_config(cls, config: FlowLMConfig, latent_dim: int) -> "FlowLMModel":
        d_model = config.transformer.d_model
        flow_mlp = SimpleMLPAdaLN.from_pydantic_config(config, latent_dim, d_model)
        conditioner = LUTConditioner(
            n_bins=config.lookup_table.n_bins,
            tokenizer_path=str(config.lookup_table.tokenizer_path),
            dim=config.lookup_table.dim,
            output_dim=d_model,
            tokenizer=config.lookup_table.tokenizer,
        )
        transformer = StreamingTransformer(
            d_model=d_model,
            num_heads=config.transformer.num_heads,
            num_layers=config.transformer.num_layers,
            dim_feedforward=int(config.transformer.hidden_scale * d_model),
            max_period=float(config.transformer.max_period),
            gelu=config.transformer.gelu,
        )
        dtype = getattr(mx, config.dtype) if config.dtype else None
        return cls(
            flow_net=flow_mlp,
            transformer=transformer,
            dim=d_model,
            conditioner=conditioner,
            ldim=latent_dim,
            dtype=dtype,
            flow_type=config.flow_type,
        )
