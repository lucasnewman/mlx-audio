"""LLaDA3.0-Live speech synthesis, adapted from inclusionAI (Apache-2.0)."""

import copy
import re
from collections import deque

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from mlx_audio.lm.models.cache import KVCache
from mlx_audio.lm.models.qwen3 import ModelArgs, Qwen3Model
from mlx_audio.tts.models.qwen3_tts.talker import ResizeMLP


def language_name(language, text):
    language = (language or "auto").lower()
    if language == "auto":
        zh = len(re.findall(r"[一-鿿]", text))
        en = len(re.findall("[a-zA-Z]", text))
        return "english" if zh < 6 and en > zh * 3 else "chinese"
    if language in ("en", "english"):
        return "english"
    if language in ("zh", "chinese"):
        return "chinese"
    raise ValueError("Expected language 'auto', 'en' or 'zh'")


def sample(logits, temperature, top_k, top_p, key):
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    logits = logits.astype(mx.float32) / temperature
    if 0 < top_k < logits.shape[-1]:
        indices = mx.argpartition(-logits, top_k - 1, axis=-1)[..., :top_k]
        logits = mx.take_along_axis(logits, indices, axis=-1)
    else:
        indices = None
    if top_p < 1:
        order = mx.argsort(-logits, axis=-1)
        logits = mx.take_along_axis(logits, order, axis=-1)
        indices = (
            order if indices is None else mx.take_along_axis(indices, order, axis=-1)
        )
        probs = mx.softmax(logits, axis=-1)
        logits = mx.where(
            mx.cumsum(probs, axis=-1) - probs > top_p, -float("inf"), logits
        )
    pick = mx.random.categorical(logits, key=key)
    if indices is None:
        return pick
    return mx.take_along_axis(indices, pick[..., None], axis=-1).squeeze(-1)


class Talker(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg["talker_config"]
        args = ModelArgs.from_dict(
            dict(c, model_type="qwen3", tie_word_embeddings=False)
        )
        self.model = Qwen3Model(args)
        width, hidden = c["text_hidden_size"], c["hidden_size"]
        self.model.text_embedding = nn.Embedding(c["text_vocab_size"], width)
        self.text_projection = ResizeMLP(width, width, hidden, bias=True)
        self.codec_head = nn.Linear(hidden, c["vocab_size"], bias=False)

    def text(self, ids):
        return self.text_projection(self.model.text_embedding(mx.array([ids])))

    def codec(self, ids):
        return self.model.embed_tokens(mx.array([ids]))

    def __call__(self, x, cache):
        return self.model(None, cache=cache, input_embeddings=x)


class TemporalAttention(nn.Module):
    """One temporal KV cache per shared or residual codebook layer."""

    def __init__(self, c):
        super().__init__()
        self.dim = c["head_dim"]
        self.q_width = c["num_heads"] * self.dim
        self.kv_width = c["num_kv_heads"] * self.dim
        self.qkvg = nn.Linear(c["dim"], 2 * (self.q_width + self.kv_width), False)
        self.out = nn.Linear(self.q_width, c["dim"], False)
        self.q_norm = nn.RMSNorm(self.dim, c["norm_eps"])
        self.k_norm = nn.RMSNorm(self.dim, c["norm_eps"])
        self.rope = nn.RoPE(self.dim, traditional=True, base=c["rope_theta"])

    def __call__(self, x, cache):
        b, t, _ = x.shape
        q, kv = self.q_width, self.kv_width
        query, key, value, gate = mx.split(
            self.qkvg(x), [q, q + kv, q + 2 * kv], axis=-1
        )

        def heads(y):
            return y.reshape(b, t, -1, self.dim).transpose(0, 2, 1, 3)

        query = self.rope(self.q_norm(heads(query)), offset=cache.offset)
        key = self.rope(self.k_norm(heads(key)), offset=cache.offset)
        key, value = cache.update_and_fetch(key, heads(value))
        out = mx.fast.scaled_dot_product_attention(
            query, key, value, scale=self.dim**-0.5, mask="causal" if t > 1 else None
        )
        return self.out(out.transpose(0, 2, 1, 3).reshape(b, t, q) * mx.sigmoid(gate))


class CodebookLayer(nn.Module):
    def __init__(self, c, residual):
        super().__init__()
        d, f = c["dim"], c["intermediate_size"]
        self.embedding = nn.Embedding(c["vocab_size"], d)
        for name in ("e_norm", "h_norm", "attn_norm", "ffn_norm"):
            setattr(self, name, nn.RMSNorm(d, c["norm_eps"]))
        self.merge = nn.Linear(2 * d, d, False)
        self.attn = TemporalAttention(c)
        self.gate = nn.Linear(d, f, False)
        self.up = nn.Linear(d, f, False)
        self.down = nn.Linear(f, d, False)
        if residual:
            self.final_norm = nn.RMSNorm(d, c["norm_eps"])

    def __call__(self, x, code, cache, extra=None):
        e = mx.zeros_like(x) if code is None else self.embedding(code)
        if extra is not None:
            e = e + extra
        x = x + self.merge(mx.concatenate([self.e_norm(e), self.h_norm(x)], axis=-1))
        x = x + self.attn(self.attn_norm(x), cache)
        y = self.ffn_norm(x)
        return x + self.down(nn.silu(self.gate(y)) * self.up(y))


class TemporalMTP(nn.Module):
    def __init__(self, c):
        super().__init__()
        if not c["attention_gate"] or not c["residual_stream"]:
            raise ValueError("Expected the gated residual LLaDA-Live MTP")
        d = c["dim"]
        self.hidden_projection = nn.Linear(c["backbone_dim"], d, False)
        self.detail_projection = nn.Linear(c["backbone_dim"], d, False)
        self.shared = [CodebookLayer(c, False) for _ in range(c["shared_layers"])]
        self.residual = [CodebookLayer(c, True) for _ in range(c["num_codebooks"] - 1)]
        self.heads = [nn.Linear(d, c["vocab_size"], False) for _ in self.residual]

    def make_cache(self):
        return [KVCache() for _ in self.shared + self.residual]

    def __call__(
        self,
        hidden,
        cache,
        code=None,
        detail=None,
        *,
        temperature=0,
        top_k=0,
        keys=None,
    ):
        # Prefix rows have no acoustic embeddings, but seed every temporal cache.
        h = self.hidden_projection(hidden)
        extra = self.detail_projection(detail) if detail is not None else None
        states = iter(cache)
        for layer in self.shared:
            h = layer(h, code, next(states), extra)
            extra = None
        codes = [code]
        for i, (layer, head) in enumerate(zip(self.residual, self.heads)):
            h = layer(h, codes[-1], next(states))
            if code is not None:
                logits = head(layer.final_norm(h))
                codes.append(sample(logits, temperature, top_k, 1, keys[i]))
        if code is not None:
            return mx.stack(codes, axis=1)


class Feedback(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg["mtp_config"]
        self.count = cfg["feedback_codebooks"]
        self.embeddings = [
            nn.Embedding(c["vocab_size"], c["backbone_dim"])
            for _ in range(c["num_codebooks"] - 1)
        ]

    def __call__(self, codes):
        main = detail = None
        for i, layer in enumerate(self.embeddings, 1):
            value = layer(codes[:, i])
            if i < self.count:
                main = value if main is None else main + value
            else:
                detail = value if detail is None else detail + value
        return main, detail


class SpeechStream:
    """A single utterance. Text can arrive while audio frames are being emitted."""

    def __init__(
        self,
        model,
        language,
        *,
        voice=None,
        instruct="",
        seed=None,
        temperature=None,
        top_k=None,
        top_p=None,
        max_talker_steps=None,
    ):
        self.model = model
        self.language = language
        cfg = self.cfg = model.config.talker
        self.c = cfg["talker_config"]
        speaker = voice or cfg["default_speaker"]
        if speaker not in cfg["speakers"]:
            raise ValueError(f"Unknown speaker {speaker!r}")
        self.temperature = (
            cfg["default_temperature"] if temperature is None else temperature
        )
        self.top_k = cfg["default_top_k"] if top_k is None else top_k
        self.top_p = cfg["default_top_p"] if top_p is None else top_p
        if self.temperature < 0 or self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid Talker sampling parameters")
        self.key = mx.random.key(cfg["default_seed"] if seed is None else seed)
        self.limit = cfg["max_past"] if max_talker_steps is None else max_talker_steps
        if self.limit <= 0:
            raise ValueError("max_talker_steps must be positive")
        self.pending = deque()
        self.seen = deque(maxlen=cfg["default_sliding_seen"])
        self.frames = self.silence = self.text_tokens = 0
        self.finished = self.done = False
        self.cache = [KVCache() for _ in model.talker.model.layers]
        self.mtp_cache = model.mtp.make_cache()
        # The shared Qwen decoder stores convolution buffers on its modules.
        # Give each call its own modules, sharing the immutable weight arrays.
        decoder = model.speech_decoder
        self.decoder = copy.deepcopy(
            decoder, {id(w): w for _, w in tree_flatten(decoder.parameters())}
        )
        self._prefix(language, cfg["speakers"][speaker]["id"], instruct)

    def _prefix(self, language, speaker, instruct):
        cfg, c, talker = self.cfg, self.c, self.model.talker
        role = "<|im_start|>assistant\n"
        if instruct:
            role = f"<|im_start|>user\n{instruct.strip()}<|im_end|>\n" + role
        role_ids = self.model.talker_tokenizer.encode(
            role, add_special_tokens=False
        ).ids
        controls = [
            c["codec_think_id"],
            c["codec_think_bos_id"],
            c["codec_language_id"][language],
            c["codec_think_eos_id"],
            speaker,
        ]
        bos, self.pad = mx.split(
            talker.text([cfg["tts_bos_token_id"], cfg["tts_pad_token_id"]]), 2, axis=1
        )
        header = mx.concatenate(
            [
                talker.text(role_ids),
                talker.codec(controls) + self.pad,
                talker.codec([c["codec_pad_id"]]) + bos,
            ],
            axis=1,
        )
        self.model.mtp(talker(header, self.cache), self.mtp_cache)
        self.feedback = talker.codec([c["codec_bos_id"]])
        self.detail = None
        self.limit = min(self.limit, cfg["max_past"] - header.shape[1] - 2)
        if self.limit < 1:
            raise ValueError("Talker instruction exceeds the context length")

    def push(self, ids, *, final=False):
        if self.finished:
            raise ValueError("Cannot append to a finished utterance")
        if final and not self.text_tokens and self.language == "english":
            # Normalize only complete utterances. A streamed fragment can end
            # in the middle of a number or a multibyte character.
            from mlx_audio.tts.models.kitten_tts.preprocess import replace_numbers

            tokenizer = self.model.talker_tokenizer
            text = tokenizer.decode(ids, skip_special_tokens=False)
            spoken = replace_numbers(text)
            if spoken != text:
                ids = tokenizer.encode(spoken, add_special_tokens=False).ids
        for token in ids:
            self.pending.append(token)
            self.text_tokens += 1
            if self.text_tokens == self.cfg["default_pad_after"]:
                self.pending.append(self.cfg["tts_pad_token_id"])
        if final:
            self.pending.append(self.cfg["tts_eos_token_id"])
            self.finished = True

    def next_frame(self):
        if self.done or (not self.pending and not self.finished):
            return None
        cfg, c, talker = self.cfg, self.c, self.model.talker
        text = talker.text([self.pending.popleft()]) if self.pending else self.pad
        hidden = talker(self.feedback + text, self.cache)
        logits = talker.codec_head(hidden).astype(mx.float32)
        if self.seen:
            ids = mx.array(list(self.seen))
            values = logits[..., ids]
            p = cfg["default_repetition_penalty"]
            logits[..., ids] = mx.where(values < 0, values * p, values / p)
        text_done = self.finished and not self.pending
        eos = c["codec_eos_token_id"]
        allowed = mx.arange(logits.shape[-1]) < cfg["mtp_config"]["vocab_size"]
        if text_done and self.frames >= 2:
            allowed = allowed | (mx.arange(logits.shape[-1]) == eos)
        keys = mx.random.split(self.key, cfg["mtp_config"]["num_codebooks"] + 1)
        self.key = keys[0]
        code = sample(
            mx.where(allowed, logits, -float("inf")),
            self.temperature,
            self.top_k,
            self.top_p,
            keys[1],
        )
        selected = code.item()
        if selected == eos:
            self.done = True
            return None
        self.seen.append(selected)
        codes = self.model.mtp(
            hidden,
            self.mtp_cache,
            code,
            self.detail,
            temperature=self.temperature,
            top_k=cfg["default_mtp_top_k"],
            keys=keys[2:],
        )
        main, self.detail = self.model.feedback(codes)
        self.feedback = talker.codec([selected]) + main
        pcm = self.decoder.streaming_step(codes)[0, 0].astype(mx.float32)
        mx.eval(pcm, self.feedback)
        self.frames += 1
        if text_done:
            quiet = (
                mx.mean(pcm.square()).item() < cfg["default_silence_rms_threshold"] ** 2
            )
            self.silence = self.silence + 1 if quiet else 0
        self.done = (
            self.frames >= self.limit
            or self.silence >= cfg["default_silence_early_stop_frames"]
        )
        return pcm
