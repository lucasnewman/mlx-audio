"""Unit tests for Libra-TTS (tiny random config, no network, no real weights)."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from tokenizers import Regex
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models, pre_tokenizers

from mlx_audio.convert import Domain, convert, get_model_type
from mlx_audio.registry import classify_model
from mlx_audio.tts.models.libra_tts import Model, ModelConfig
from mlx_audio.tts.models.libra_tts.frontend import normalize_v2
from mlx_audio.tts.models.libra_tts.libra_tts import (
    LowRankEmbedding,
    LowRankLinear,
    _gumbel_argmax,
    end_run_on,
    trim_end_blip,
)
from mlx_audio.tts.models.libra_tts.prompt import Prompt, Tokenizer, build_prompt
from mlx_audio.tts.utils import MODEL_REMAPPING
from mlx_audio.tts.utils import convert as convert_tts
from mlx_audio.tts.utils import load
from mlx_audio.utils import DEFAULT_ALLOW_PATTERNS


def _make_tiny_tokenizer(path: Path) -> None:
    vocab = {
        "[UNK]": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "assistant": 3,
        "user": 4,
        "\n": 5,
        "Hello": 6,
        "world": 7,
        "from": 8,
        "Libra": 9,
        ".": 10,
        "warm": 11,
        "and": 12,
        "gentle": 13,
        ",": 14,
        "slowly": 15,
    }
    tok = HFTokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex(r"<\|im_start\|>|<\|im_end\|>|\n|[.,]| "),
        behavior="isolated",
    )
    tok.save(str(path / "tokenizer.json"))


def _tiny_config_dict(model_path: Path | None = None) -> dict:
    # Keep dims divisible by 64 where quantization tests apply (or small powers of 2)
    return {
        "model_type": "libra-tts",
        "name": "Libra-TTS-Tiny",
        "sample_rate": 400,
        "frame_rate": 12.5,
        "max_frames": 32,
        "talker": {
            "layers": 2,
            "heads": 2,
            "kv_heads": 1,
            "head_dim": 8,
            "intermediate": 32,
            "eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden": 16,
            "vocab": 48,
            "rank": 8,
        },
        "predictor": {
            "layers": 2,
            "heads": 2,
            "kv_heads": 1,
            "head_dim": 8,
            "intermediate": 16,
            "eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden": 8,
            "vocab": 32,
            "rank": 4,
        },
        "num_code_groups": 4,
        "codebook_size": 32,
        "text_vocab_size": 32,
        "text_emb_rank": 8,
        "codec_emb_rank": None,
        "pred_emb_rank": 4,
        "pred_head_rank": 4,
        "tokens": {
            "im_start": 1,
            "im_end": 2,
            "assistant": 3,
            "user": 4,
            "newline": 5,
            "tts_pad": 20,
            "tts_bos": 21,
            "tts_eos": 22,
        },
        "codec_ids": {
            "pad": 34,
            "bos": 35,
            "eos": 36,
            "think": 37,
            "nothink": 38,
            "think_bos": 39,
            "think_eos": 40,
        },
        "suppressed_code0": [32, 48],
        "sampling": {
            "temperature": 0.5,
            "top_k": 16,
            "repetition_penalty": 1.05,
            "min_new_frames": 2,
            "sub_temperature": 0.5,
            "sub_top_k": 16,
        },
        "languages": {
            "en": {"name": "english", "id": 41, "chars_per_second": 13.8},
            "fr": {"name": "french", "id": 42, "chars_per_second": 15.3},
        },
        "voices": [
            {"name": "nina", "display": "Nina", "gender": "female", "id": 45},
            {"name": "jon", "display": "Jon", "gender": "male", "id": 46},
        ],
        "default_voice": "nina",
        "styles": {
            "warm": ["warm and gentle", "soft and kind"],
            "calm": ["calm and soothing"],
        },
        "paces": {"slow": "slowly", "fast": "quickly"},
        "tags": ["<laugh>", "<sigh>"],
        "codec": {
            "num_quantizers": 4,
            "codebook_size": 32,
            "codebook_dim": 8,
            "hidden_size": 16,
            "latent_dim": 16,
            "decoder_dim": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "head_dim": 8,
            "intermediate_size": 16,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000,
            "sliding_window": 8,
            "upsample_rates": [4, 2],
            "upsampling_ratios": [2, 2],
            "decode_upsample_rate": 32,
        },
        "precision": {
            "model": "bfloat16",
            "codec_head": "float32",
            "codec_body": "float16",
        },
        **({"model_path": str(model_path)} if model_path is not None else {}),
    }


def _build_raw_checkpoint(
    root: Path, cfg_dict: dict, include_frontend: bool = True
) -> None:
    """Write synthetic raw model.safetensors + codec.safetensors matching Ekam/Libra-TTS."""
    with open(root / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f)
    _make_tiny_tokenizer(root)
    if include_frontend:
        fe = root / "frontend"
        fe.mkdir(parents=True, exist_ok=True)
        (fe / "en_lexicon.tsv").write_text(
            "Libra\tL IY1 B R AH0\tfold\n", encoding="utf-8"
        )
        (fe / "en_acronyms.txt").write_text("TTS\n", encoding="utf-8")
        (fe / "zh_rare_tokens.json").write_text('{"ids": []}\n', encoding="utf-8")

    rng = np.random.default_rng(1234)

    def r_bf16(shape):
        return mx.array(
            (rng.standard_normal(shape) * 0.08).astype(np.float32), dtype=mx.bfloat16
        )

    def r_f32(shape):
        return mx.array((rng.standard_normal(shape) * 0.08).astype(np.float32))

    def r_f16(shape):
        return mx.array(
            (rng.standard_normal(shape) * 0.08).astype(np.float32), dtype=mx.float16
        )

    t = cfg_dict["talker"]
    p = cfg_dict["predictor"]
    c = cfg_dict["codec"]
    n_res = cfg_dict["num_code_groups"] - 1

    model_w = {
        "text_emb.A": r_bf16((cfg_dict["text_vocab_size"], cfg_dict["text_emb_rank"])),
        "text_emb.B": r_bf16((cfg_dict["text_emb_rank"], t["hidden"])),
        "codec_emb.W": r_bf16((t["vocab"], t["hidden"])),
        "fc1.W": r_bf16((t["hidden"], t["hidden"])),
        "fc1.b": r_bf16((t["hidden"],)),
        "fc2.W": r_bf16((t["hidden"], t["hidden"])),
        "fc2.b": r_bf16((t["hidden"],)),
        "codec_head.W": r_bf16((t["vocab"], t["hidden"])),
        "pred_proj.W": r_bf16((p["hidden"], t["hidden"])),
        "pred_proj.b": r_bf16((p["hidden"],)),
        "talker.norm": mx.ones((t["hidden"],), dtype=mx.bfloat16),
        "predictor.norm": mx.ones((p["hidden"],), dtype=mx.bfloat16),
    }

    for name, sc in (("talker", t), ("predictor", p)):
        q_dim = sc["heads"] * sc["head_dim"]
        kv_dim = sc["kv_heads"] * sc["head_dim"]
        r = sc["rank"]
        proj_shapes = {
            "q": (q_dim, sc["hidden"]),
            "k": (kv_dim, sc["hidden"]),
            "v": (kv_dim, sc["hidden"]),
            "o": (sc["hidden"], q_dim),
            "gate": (sc["intermediate"], sc["hidden"]),
            "up": (sc["intermediate"], sc["hidden"]),
            "down": (sc["hidden"], sc["intermediate"]),
        }
        for k in range(sc["layers"]):
            model_w[f"{name}.{k}.ln1"] = mx.ones((sc["hidden"],), dtype=mx.bfloat16)
            model_w[f"{name}.{k}.ln2"] = mx.ones((sc["hidden"],), dtype=mx.bfloat16)
            model_w[f"{name}.{k}.qn"] = mx.ones((sc["head_dim"],), dtype=mx.bfloat16)
            model_w[f"{name}.{k}.kn"] = mx.ones((sc["head_dim"],), dtype=mx.bfloat16)
            for proj, (out_d, in_d) in proj_shapes.items():
                model_w[f"{name}.{k}.{proj}.U"] = r_bf16((out_d, r))
                model_w[f"{name}.{k}.{proj}.V"] = r_bf16((r, in_d))

    for i in range(n_res):
        model_w[f"pred_emb.{i}.A"] = r_bf16(
            (cfg_dict["codebook_size"], cfg_dict["pred_emb_rank"])
        )
        model_w[f"pred_emb.{i}.B"] = r_bf16((cfg_dict["pred_emb_rank"], t["hidden"]))
        model_w[f"pred_head.{i}.U"] = r_bf16((p["vocab"], cfg_dict["pred_head_rank"]))
        model_w[f"pred_head.{i}.V"] = r_bf16((cfg_dict["pred_head_rank"], p["hidden"]))

    # Codec weights (fp32 head, fp16 body, fp32 snake & conv_out.b)
    q_dim_c = c["num_attention_heads"] * c["head_dim"]
    codec_w = {
        "head.cb_first": r_f32((c["codebook_size"], c["codebook_dim"])),
        "head.cb_rest": r_f32(
            ((c["num_quantizers"] - 1) * c["codebook_size"], c["codebook_dim"])
        ),
        "head.proj_first": r_f32((c["codebook_dim"], c["hidden_size"])),
        "head.proj_rest": r_f32((c["codebook_dim"], c["hidden_size"])),
        "head.pre_conv.w": r_f32((c["latent_dim"], 3, c["hidden_size"])),
        "head.pre_conv.b": r_f32((c["latent_dim"],)),
        "head.tr.in_w": r_f32((c["latent_dim"], c["hidden_size"])),
        "head.tr.in_b": r_f32((c["hidden_size"],)),
        "head.tr.norm": mx.ones((c["hidden_size"],), dtype=mx.float32),
        "head.tr.out_w": r_f32((c["hidden_size"], c["latent_dim"])),
        "head.tr.out_b": r_f32((c["latent_dim"],)),
        "head.conv0.w": r_f32((c["decoder_dim"], 7, c["latent_dim"])),
        "head.conv0.b": r_f32((c["decoder_dim"],)),
    }
    for k in range(c["num_hidden_layers"]):
        pfx = f"head.tr.layers.{k}"
        codec_w[f"{pfx}.ln1"] = mx.ones((c["hidden_size"],), dtype=mx.float32)
        codec_w[f"{pfx}.ln2"] = mx.ones((c["hidden_size"],), dtype=mx.float32)
        codec_w[f"{pfx}.ls1"] = mx.full((c["hidden_size"],), 0.1, dtype=mx.float32)
        codec_w[f"{pfx}.ls2"] = mx.full((c["hidden_size"],), 0.1, dtype=mx.float32)
        codec_w[f"{pfx}.wqkv"] = r_f32((c["hidden_size"], 3 * q_dim_c))
        codec_w[f"{pfx}.wo"] = r_f32((q_dim_c, c["hidden_size"]))
        codec_w[f"{pfx}.wgu"] = r_f32((c["hidden_size"], 2 * c["intermediate_size"]))
        codec_w[f"{pfx}.wd"] = r_f32((c["intermediate_size"], c["hidden_size"]))

    for idx, ratio in enumerate(c["upsampling_ratios"]):
        pfx = f"head.up.{idx}"
        ld = c["latent_dim"]
        codec_w[f"{pfx}.tw"] = r_f32((ld, ratio * ld))
        codec_w[f"{pfx}.tb"] = r_f32((ratio * ld,))
        codec_w[f"{pfx}.dw_w"] = r_f32((7, ld))
        codec_w[f"{pfx}.dw_b"] = r_f32((ld,))
        codec_w[f"{pfx}.ln_w"] = mx.ones((ld,), dtype=mx.float32)
        codec_w[f"{pfx}.ln_b"] = mx.zeros((ld,), dtype=mx.float32)
        codec_w[f"{pfx}.w1"] = r_f32((ld, 4 * ld))
        codec_w[f"{pfx}.b1"] = r_f32((4 * ld,))
        codec_w[f"{pfx}.w2"] = r_f32((4 * ld, ld))
        codec_w[f"{pfx}.b2"] = r_f32((ld,))
        codec_w[f"{pfx}.gamma"] = mx.full((ld,), 0.1, dtype=mx.float32)

    dim = c["decoder_dim"]
    for idx, rate in enumerate(c["upsample_rates"]):
        out_dim = dim // 2
        pfx = f"body.blocks.{idx}"
        codec_w[f"{pfx}.snake.a"] = mx.ones((dim,), dtype=mx.float32)
        codec_w[f"{pfx}.snake.ib"] = mx.ones((dim,), dtype=mx.float32)
        codec_w[f"{pfx}.tw_a"] = r_f16((dim, rate * out_dim))
        codec_w[f"{pfx}.tw_b"] = r_f16((dim, rate * out_dim))
        codec_w[f"{pfx}.tb"] = r_f16((rate * out_dim,))
        for r_idx in range(3):
            rp = f"{pfx}.res.{r_idx}"
            codec_w[f"{rp}.s1.a"] = mx.ones((out_dim,), dtype=mx.float32)
            codec_w[f"{rp}.s1.ib"] = mx.ones((out_dim,), dtype=mx.float32)
            codec_w[f"{rp}.c1.w"] = r_f16((7, out_dim, out_dim))
            codec_w[f"{rp}.c1.b"] = r_f16((out_dim,))
            codec_w[f"{rp}.s2.a"] = mx.ones((out_dim,), dtype=mx.float32)
            codec_w[f"{rp}.s2.ib"] = mx.ones((out_dim,), dtype=mx.float32)
            codec_w[f"{rp}.w2"] = r_f16((out_dim, out_dim))
            codec_w[f"{rp}.b2"] = r_f16((out_dim,))
        dim = out_dim

    codec_w["body.snake_out.a"] = mx.ones((dim,), dtype=mx.float32)
    codec_w["body.snake_out.ib"] = mx.ones((dim,), dtype=mx.float32)
    codec_w["body.conv_out.w"] = r_f16((dim, 7))
    codec_w["body.conv_out.b"] = mx.zeros((1,), dtype=mx.float32)

    mx.save_safetensors(str(root / "model.safetensors"), model_w)
    mx.save_safetensors(str(root / "codec.safetensors"), codec_w)


class TestLibraTTS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.model_dir = Path(cls._tmpdir.name)
        cls.cfg_dict = _tiny_config_dict()
        _build_raw_checkpoint(cls.model_dir, cls.cfg_dict, include_frontend=True)
        cls.model = load(cls.model_dir, strict=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_remapping_registry_and_allow_patterns(self):
        self.assertEqual(MODEL_REMAPPING["libra-tts"], "libra_tts")
        self.assertEqual(MODEL_REMAPPING["libra_tts"], "libra_tts")
        self.assertEqual(classify_model("libra-tts"), "tts")
        self.assertEqual(classify_model("libra_tts"), "tts")
        self.assertIn("*.tsv", DEFAULT_ALLOW_PATTERNS)

    def test_load_strict_shapes_and_precision(self):
        m = self.model
        self.assertEqual(m.sample_rate, 400)
        self.assertEqual(m.voices, ["nina", "jon"])
        self.assertEqual(m.languages, ["en", "fr"])
        self.assertEqual(m.styles, ["warm", "calm"])
        self.assertEqual(m.tags, ["<laugh>", "<sigh>"])

        # Low-rank projections are two nn.Linear layers (v, u)
        self.assertIsInstance(m.talker.layers[0].q, LowRankLinear)
        self.assertIsInstance(m.talker.layers[0].q.v, nn.Linear)
        self.assertIsInstance(m.talker.layers[0].q.u, nn.Linear)
        self.assertIsInstance(m.text_emb, LowRankEmbedding)
        self.assertIsInstance(m.pred_emb[0], LowRankEmbedding)
        self.assertIsInstance(m.pred_head[0], LowRankLinear)

        # Precision preserved: bf16 model, fp32 codec head, fp16 codec body
        self.assertEqual(m.codec_emb.weight.dtype, mx.bfloat16)
        self.assertEqual(m.talker.layers[0].q.v.weight.dtype, mx.bfloat16)
        self.assertEqual(m.predictor.layers[0].down.u.weight.dtype, mx.bfloat16)
        self.assertEqual(m.decoder.head.cb_first.dtype, mx.float32)
        self.assertEqual(m.decoder.head.pre_conv.w.dtype, mx.float32)
        self.assertEqual(m.decoder.body.blocks[0].tw_a.dtype, mx.float16)
        self.assertEqual(m.decoder.body.blocks[0].snake.a.dtype, mx.float32)
        self.assertEqual(m.decoder.body.conv_out.w.dtype, mx.float16)
        self.assertEqual(m.decoder.body.conv_out.b.dtype, mx.float32)

    def test_sanitize_is_idempotent_and_strict_matches_exact_keys(self):
        raw = {}
        raw.update(mx.load(str(self.model_dir / "model.safetensors")))
        raw.update(mx.load(str(self.model_dir / "codec.safetensors")))
        fresh = Model(ModelConfig.from_dict(self.cfg_dict))
        sanitized = fresh.sanitize(raw)
        expected_keys = set(dict(tree_flatten(fresh.parameters())).keys())
        self.assertEqual(set(sanitized.keys()), expected_keys)
        # Re-sanitizing already-sanitized weights is a no-op
        resanitized = fresh.sanitize(sanitized)
        self.assertEqual(set(resanitized.keys()), expected_keys)
        # A converted folder that still holds the original codec.safetensors loads
        mixed = {**sanitized, **mx.load(str(self.model_dir / "codec.safetensors"))}
        self.assertEqual(set(fresh.sanitize(mixed).keys()), expected_keys)
        # Verify text_emb.B was transposed for nn.Linear(rank, hidden)
        self.assertEqual(
            sanitized["text_emb.proj.weight"].shape,
            (self.cfg_dict["talker"]["hidden"], self.cfg_dict["text_emb_rank"]),
        )
        np.testing.assert_array_equal(
            np.asarray(sanitized["text_emb.proj.weight"].astype(mx.float32)),
            np.asarray(raw["text_emb.B"].T.astype(mx.float32)),
        )

    def test_convert_recognizes_and_reloads_the_model(self):
        self.assertEqual(
            get_model_type({"model_type": "libra-tts"}, Path("/x/model"), Domain.TTS),
            "libra_tts",
        )
        with (
            tempfile.TemporaryDirectory() as td,
            patch(
                "mlx_audio.convert.snapshot_download", return_value=str(self.model_dir)
            ) as download,
        ):
            convert(hf_path="Ekam/Libra-TTS", mlx_path=td)
            self.assertIn("*.tsv", download.call_args.kwargs["allow_patterns"])
            self.assertFalse((Path(td) / "codec.safetensors").exists())
            lexicon = Path("frontend/en_lexicon.tsv")
            self.assertEqual(
                (Path(td) / lexicon).read_bytes(),
                (self.model_dir / lexicon).read_bytes(),
            )
            result = next(load(Path(td), strict=True).generate("Hello.", max_tokens=4))
            self.assertGreater(result.samples, 0)

    def test_convert_dtype_preserves_decoder_precision(self):
        for dtype in ("float16", "bfloat16", "float32"):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as td:
                convert(hf_path=str(self.model_dir), mlx_path=td, dtype=dtype)
                model = load(Path(td), strict=True)
                self.assertEqual(model.fc1.weight.dtype, getattr(mx, dtype))
                self.assertEqual(model.decoder.head.pre_conv.w.dtype, mx.float32)
                self.assertEqual(
                    model.decoder.body.blocks[0].res[0].c1.w.dtype, mx.float16
                )
                result = next(model.generate("Hello.", max_tokens=4))
                self.assertGreater(result.samples, 0)
                self.assertTrue(np.isfinite(np.asarray(result.audio)).all())

    def test_quantized_converters_use_libra_supporting_files(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "source"
            source.mkdir()
            cfg = _tiny_config_dict()
            cfg["talker"]["hidden"] = 64  # Make fc1 eligible for quantization.
            _build_raw_checkpoint(source, cfg)
            (source / "unrelated.txt").write_text("skip me")
            lexicon = Path("frontend/en_lexicon.tsv")

            for converter in (convert, convert_tts):
                with self.subTest(converter=converter.__module__):
                    dest = Path(td) / converter.__module__
                    converter(
                        hf_path=str(source),
                        mlx_path=str(dest),
                        quantize=True,
                        dtype="float16",
                    )
                    self.assertFalse((dest / "codec.safetensors").exists())
                    self.assertFalse((dest / "unrelated.txt").exists())
                    self.assertEqual(
                        (dest / lexicon).read_bytes(), (source / lexicon).read_bytes()
                    )
                    model = load(dest, strict=True)
                    self.assertIsInstance(model.fc1, nn.QuantizedLinear)
                    self.assertEqual(model.decoder.head.pre_conv.w.dtype, mx.float32)
                    self.assertGreater(
                        next(model.generate("Hello.", max_tokens=4)).samples, 0
                    )

    def test_quantization_predicate_quantizes_linears_and_skips_codec(self):
        # Build a tiny model whose linear dims are divisible by 64 for nn.quantize
        cfg = _tiny_config_dict()
        cfg["talker"].update(
            hidden=64, heads=2, kv_heads=1, head_dim=32, intermediate=128, rank=64
        )
        cfg["predictor"].update(
            hidden=64, heads=2, kv_heads=1, head_dim=32, intermediate=64, rank=64
        )
        cfg["text_emb_rank"] = 64
        cfg["pred_emb_rank"] = 64
        cfg["pred_head_rank"] = 64
        m = Model(ModelConfig.from_dict(cfg))

        def pred(path, mod):
            return (
                hasattr(mod, "weight")
                and mod.weight.shape[-1] % 64 == 0
                and hasattr(mod, "to_quantized")
                and m.model_quant_predicate(path, mod)
            )

        nn.quantize(m, group_size=64, bits=4, class_predicate=pred)
        self.assertIsInstance(m.talker.layers[0].q.v, nn.QuantizedLinear)
        self.assertIsInstance(m.talker.layers[0].q.u, nn.QuantizedLinear)
        self.assertIsInstance(m.predictor.layers[0].down.v, nn.QuantizedLinear)
        self.assertIsInstance(m.pred_head[0].u, nn.QuantizedLinear)
        self.assertIsInstance(m.fc1, nn.QuantizedLinear)
        self.assertIsInstance(m.codec_emb, nn.Embedding)
        self.assertEqual(m.decoder.head.cb_first.dtype, mx.float32)
        self.assertEqual(m.decoder.body.blocks[0].tw_a.dtype, mx.float16)

    def test_phone_numbers_with_native_digits(self):
        for lang, number, expected in (
            ("hi", "९८७-६५४-३२१०", "नौ आठ सात, छह पाँच चार, तीन दो एक शून्य"),
            ("ur", "۹۸۷-۶۵۴-۳۲۱۰", "نو آٹھ سات, چھ پانچ چار, تین دو ایک صفر"),
        ):
            with self.subTest(lang=lang):
                self.assertEqual(normalize_v2(number, lang), expected)
                self.assertEqual(normalize_v2("987-654-3210", lang), expected)

    def test_one_is_shortened_before_thousands_and_millions(self):
        for lang, text, expected in (
            ("es", "21.000 personas", "veintiún mil personas"),
            ("es", "31.000 casas", "treinta y un mil casas"),
            ("es", "101.500 €", "ciento un mil quinientos €"),
            ("es", "21.000.000 de euros", "veintiún millones de euros"),
            ("es", "1.021", "mil veintiuno"),
            ("es", "1.000", "mil"),
            ("de", "101.000 Euro", "einhunderteintausend Euro"),
            ("de", "1.000 Euro", "eintausend Euro"),
            ("de", "1.001", "eintausendeins"),
        ):
            with self.subTest(lang=lang, text=text):
                self.assertEqual(normalize_v2(text, lang), expected)

    def test_portuguese_numbers_agree_and_join_like_written_words(self):
        for text, expected in (
            ("1.002 pessoas", "mil e duas pessoas"),
            ("1.001 noites", "mil e uma noites"),
            ("21.000 pessoas", "vinte e uma mil pessoas"),
            ("2.300 casas", "duas mil e trezentas casas"),
            ("1.500 mulheres", "mil e quinhentas mulheres"),
            ("1.002 euros", "mil e dois euros"),
            ("21.000 euros", "vinte e um mil euros"),
            ("1.002 corações", "mil e dois corações"),
            ("21.000 calções", "vinte e um mil calções"),
            ("2.300 CALÇÕES.", "dois mil e trezentos CALÇÕES."),
            ("1.002 decorações", "mil e duas decorações"),
            # "e" follows a million only before a remainder below 100 or a round hundred
            (
                "1.234.567 euros",
                "um milhão duzentos e trinta e quatro mil "
                "quinhentos e sessenta e sete euros",
            ),
            ("1.200.000 euros", "um milhão e duzentos mil euros"),
            ("2.000.001 euros", "dois milhões e um euros"),
            # "milhão" is masculine, whatever is counted
            ("1.000.002 pessoas", "um milhão e duas pessoas"),
            (
                "202.002.202 pessoas",
                "duzentos e dois milhões duas mil duzentas e duas pessoas",
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize_v2(text, "pt"), expected)

    def test_yuan_and_yen_rules_only_expand_whole_amounts(self):
        for lang, unit in (("zh", "元"), ("ja", "円")):
            with self.subTest(lang=lang):
                for amount in ("¥1,234.56", "￥ 12,345,678.90", "¥1234.56"):
                    self.assertEqual(normalize_v2(amount, lang), amount)
                self.assertEqual(
                    normalize_v2("¥6,830, ￥7", lang), f"六千八百三十{unit}, 七{unit}"
                )

    def test_mixed_numbers_keep_the_whole_part(self):
        for text, expected in (
            ("Add 1 1/2 tsp. of salt.", "Add 1 and one half teaspoons of salt."),
            ("Add 1-1/2 tbsp. oil", "Add 1 and one half tablespoons oil"),
            ("1 tsp. + 1-1/2 cups", "1 teaspoon + 1 and one half cups"),
            ("1-1/2 tsp. + 1 tsp.", "1 and one half teaspoons + 1 teaspoon"),
            ("1-1/2-inch screws", "1 and one half-inch screws"),
            ("1 1/2 = 1.5", "1 and one half = 1.5"),
            ("2 1/4 cup milk", "2 and one quarter cup milk"),
            ("1-1 1/2 cups", "1-1 and one half cups"),
            ("5 3/4 inches wide", "5 and three quarters inches wide"),
            ("1,000 1/2 pounds", "one thousand and one half pounds"),
            # Not mixed numbers
            ("1/2 tsp. of salt", "half a teaspoon of salt"),
            ("In 2024 1/2 of them", "In 2024 one half of them"),
            ("Room 12, 1/2 full", "Room 12, one half full"),
            ("10 1/7 inches", "10 1/7 inches"),
            ("5 1/2/2025", "5 1/2/2025"),
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize_v2(text, "en"), expected)

    def test_mixed_numbers_preserve_subtraction(self):
        for text, expected in (
            ("1-1/2 = 0.5", "1-one half = 0.5"),
            ("0.5=1-1/2", "0.5=1-one half"),
            ("(3-1/2) × 4", "(3-one half) × 4"),
            ("2-1/2-1/4", "2-one half-one quarter"),
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize_v2(text, "en"), expected)

    def test_fraction_after_iso_date_is_not_a_mixed_number(self):
        self.assertEqual(
            normalize_v2("By 2026-03-01 3/4 of the work was done.", "en"),
            "By 2026-03-01 three quarters of the work was done.",
        )

    def test_prompt_layout_plain_and_styled(self):
        cfg = self.model.config
        tok = Tokenizer(cfg)
        ids = tok.encode("Hello world")
        p = build_prompt(cfg, ids, voice="nina", lang="en")
        n_text = len(ids) - 8
        # role(3) + ctrl(6) + text(n_text) + eos(1) + pad(1)
        self.assertEqual(len(p), 3 + 6 + n_text + 2)
        self.assertEqual(list(p.text_ids[:3]), [1, 3, 5])
        self.assertEqual(list(p.codec_mask[:3]), [False, False, False])
        self.assertEqual(
            list(p.text_ids[3:9]),
            [20, 20, 20, 20, 20, 21],
        )
        self.assertEqual(
            list(p.codec_ids[3:9]),
            [37, 39, 41, 40, 45, 34],
        )
        self.assertTrue(all(p.codec_mask[3:]))
        self.assertEqual(int(p.text_ids[-2]), 22)  # tts_eos
        self.assertEqual(int(p.text_ids[-1]), 20)  # tts_pad
        self.assertEqual(int(p.codec_ids[-2]), 34)  # codec pad
        self.assertEqual(int(p.codec_ids[-1]), 35)  # codec bos

        # With style + pace
        inst = cfg.style_text("warm", "slow")
        self.assertEqual(inst, "warm and gentle, slowly")
        self.assertEqual(cfg.style_text("warm, slow"), "warm and gentle, slowly")
        style_ids = tok.encode_style(inst)
        ps = build_prompt(cfg, ids, voice="jon", lang="fr", style_ids=style_ids)
        self.assertEqual(len(ps), len(style_ids) + len(p))
        self.assertEqual(list(ps.text_ids[: len(style_ids)]), style_ids)
        self.assertFalse(any(ps.codec_mask[: len(style_ids) + 3]))
        ctrl_start = len(style_ids) + 3
        self.assertEqual(int(ps.codec_ids[ctrl_start + 2]), 42)  # fr
        self.assertEqual(int(ps.codec_ids[ctrl_start + 4]), 46)  # jon

    def test_gumbel_sampling_respects_mask_when_draw_rounds_to_one(self):
        # On the first frame of generate(seed=12303), token 2735 draws 1.0.
        seed = mx.array([(12303 * 1000003) & 0x7FFFFFFF], dtype=mx.uint32)
        logits = mx.where(mx.arange(3072)[None, :] < 2048, 0.0, -mx.inf)
        code = _gumbel_argmax(logits, seed, frame=mx.array([0]), group=0)
        self.assertLess(code.item(), 2048)

    def test_zero_temperature_uses_greedy_codes_after_masking(self):
        m = load(self.model_dir, strict=True)
        cfg = m.config
        prompt = build_prompt(cfg, Tokenizer(cfg).encode("Hello."), "nina", "en")
        # Increasing logits make the last allowed code the unique maximum.
        # Control tokens are suppressed and EOS is only allowed after frame one.
        m.codec_head = lambda h: mx.arange(cfg.talker.vocab, dtype=mx.float32)[None]
        m.pred_head = [
            lambda h: mx.arange(cfg.predictor.vocab, dtype=mx.float32)[None]
            for _ in m.pred_head
        ]
        cfg.sampling.temperature = cfg.sampling.sub_temperature = 0.0
        cfg.sampling.min_new_frames = 1
        for seed in (0, 42):
            codes = m.generate_codes(prompt, seed=seed, max_frames=3)
            np.testing.assert_array_equal(codes, [[31, 31, 31, 31]])

    def test_talker_cache_matches_full_forward(self):
        # Use float32 clone so bf16 rounding doesn't obscure numerical equivalence
        m = Model(ModelConfig.from_dict(self.cfg_dict))
        mx.eval(m.parameters())
        rng = np.random.default_rng(7)
        p_len, steps = 6, 4
        seq = mx.array(
            rng.standard_normal(
                (1, p_len + steps, self.cfg_dict["talker"]["hidden"])
            ).astype(np.float32)
        )

        # Full causal forward
        full_out = m.talker(seq, mask="causal")

        # Prefill + step-by-step cached decode
        talker = m.talker
        cap = 64
        kc = [mx.zeros((1, talker.n_kv, cap, talker.head_dim)) for _ in talker.layers]
        vc = [mx.zeros((1, talker.n_kv, cap, talker.head_dim)) for _ in talker.layers]
        x = seq[:, :p_len, :]
        mask = mx.array(np.tril(np.ones((p_len, p_len), dtype=bool))[None, None])
        ks, vs = [None] * len(talker.layers), [None] * len(talker.layers)
        for i, layer in enumerate(talker.layers):

            def _pre(k, v, idx=i):
                ks[idx], vs[idx] = k, v
                return k, v

            x = layer.call_with_cache(x, 0, _pre, mask)
        h_prefill = talker.norm(x)
        for i in range(len(talker.layers)):
            kc[i][:, :, :p_len, :] = ks[i]
            vc[i][:, :, :p_len, :] = vs[i]

        cached_steps = [h_prefill]
        for s_idx in range(steps):
            pos_int = p_len + s_idx
            pos = mx.array(np.array([pos_int], dtype=np.int32))
            step_mask = (mx.arange(cap)[None, :] <= pos[:, None])[:, None, None, :]
            idx_arr = mx.broadcast_to(
                pos[:, None, None, None], (1, talker.n_kv, 1, talker.head_dim)
            )
            xs = seq[:, pos_int : pos_int + 1, :]
            for i, layer in enumerate(talker.layers):

                def _step(k, v, idx=i):
                    kc[idx] = mx.put_along_axis(kc[idx], idx_arr, k, axis=2)
                    vc[idx] = mx.put_along_axis(vc[idx], idx_arr, v, axis=2)
                    return kc[idx], vc[idx]

                xs = layer.call_with_cache(xs, pos, _step, step_mask)
            cached_steps.append(talker.norm(xs))

        cached_out = mx.concatenate(cached_steps, axis=1)
        mx.eval(full_out, cached_out)
        max_diff = float(mx.max(mx.abs(full_out - cached_out)).item())
        # Metal may round float32 matmuls (TF32), so allow for that
        self.assertLess(max_diff, 2e-3)

    def test_predictor_cache_matches_full_forward(self):
        m = Model(ModelConfig.from_dict(self.cfg_dict))
        mx.eval(m.parameters())
        rng = np.random.default_rng(19)
        pred = m.predictor
        seq_len = self.cfg_dict["num_code_groups"]
        seq = mx.array(
            rng.standard_normal(
                (1, seq_len, self.cfg_dict["predictor"]["hidden"])
            ).astype(np.float32)
        )
        full_out = pred(seq, mask="causal")

        kc = [None] * len(pred.layers)
        vc = [None] * len(pred.layers)

        def _make_kvw(idx):
            def _kvw(k, v):
                if kc[idx] is None:
                    kc[idx], vc[idx] = k, v
                else:
                    kc[idx] = mx.concatenate([kc[idx], k], axis=2)
                    vc[idx] = mx.concatenate([vc[idx], v], axis=2)
                return kc[idx], vc[idx]

            return _kvw

        x = seq[:, :2, :]
        for i, layer in enumerate(pred.layers):
            x = layer.call_with_cache(x, 0, _make_kvw(i), "causal")
        cached = [pred.norm(x)]
        for pos in range(2, seq_len):
            xs = seq[:, pos : pos + 1, :]
            for i, layer in enumerate(pred.layers):
                xs = layer.call_with_cache(xs, pos, _make_kvw(i), None)
            cached.append(pred.norm(xs))
        cached_out = mx.concatenate(cached, axis=1)
        mx.eval(full_out, cached_out)
        self.assertLess(float(mx.max(mx.abs(full_out - cached_out)).item()), 2e-3)

    def test_codec_chunked_decode_matches_full_decode(self):
        rng = np.random.default_rng(99)
        codes = rng.integers(
            0,
            self.cfg_dict["codebook_size"],
            size=(9, self.cfg_dict["num_code_groups"]),
            dtype=np.int32,
        )
        full_wav = self.model.decoder.decode(codes)
        self.assertEqual(
            full_wav.shape, (9 * self.cfg_dict["codec"]["decode_upsample_rate"],)
        )

        # Stream in unequal small chunks (2, 3, 4 frames)
        state = self.model.decoder.initial_state()
        chunks = []
        pos = 0
        for sz in (2, 3, 4):
            y, state = self.model.decoder.decode_chunk(
                state, codes[pos : pos + sz], pos
            )
            chunks.append(y)
            pos += sz
        streamed = np.concatenate(chunks)
        self.assertEqual(streamed.shape, full_wav.shape)
        self.assertLess(float(np.max(np.abs(full_wav - streamed))), 5e-3)

    def test_streaming_chunks_add_up_to_non_streaming_audio(self):
        non_stream = list(
            self.model.generate(
                text="Hello world.",
                voice="nina",
                lang_code="en",
                seed=42,
                min_new_frames=8,
                max_tokens=10,
                stream=False,
            )
        )
        self.assertEqual(len(non_stream), 1)
        full_audio = np.asarray(non_stream[0].audio, dtype=np.float32)
        self.assertGreater(full_audio.size, 0)
        self.assertEqual(non_stream[0].samples, full_audio.size)
        self.assertFalse(non_stream[0].is_streaming_chunk)
        self.assertFalse(non_stream[0].is_final_chunk)

        # streaming_interval = 0.24s -> 3 frames per chunk at 12.5 Hz
        chunks = list(
            self.model.generate(
                text="Hello world.",
                voice="nina",
                lang_code="en",
                seed=42,
                min_new_frames=8,
                max_tokens=10,
                stream=True,
                streaming_interval=0.24,
            )
        )
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.is_streaming_chunk for c in chunks))
        self.assertTrue(all(not c.is_final_chunk for c in chunks[:-1]))
        self.assertTrue(chunks[-1].is_final_chunk)

        joined = np.concatenate([np.asarray(c.audio, dtype=np.float32) for c in chunks])
        self.assertEqual(joined.shape, full_audio.shape)
        self.assertLess(float(np.max(np.abs(joined - full_audio))), 5e-3)

        # Deterministic: same seed reproduces identical audio
        repeat = list(
            self.model.generate(
                text="Hello world.",
                voice="nina",
                lang_code="en",
                seed=42,
                min_new_frames=8,
                max_tokens=10,
                stream=False,
            )
        )
        np.testing.assert_array_equal(
            full_audio, np.asarray(repeat[0].audio, dtype=np.float32)
        )

    def test_streaming_trims_blips_across_chunk_boundaries(self):
        m = load(self.model_dir, strict=True)
        spf = m.config.codec.decode_upsample_rate
        frames = np.zeros((12, m.config.num_code_groups), dtype=np.int16)
        # The blip crosses the last one-frame boundary. Speech can end well
        # before the buffered tail, but silence alone must not trigger a cut.
        for speech_frames in (4, 8, 10, 0):
            wav = np.zeros(len(frames) * spf, dtype=np.float32)
            wav[: speech_frames * spf] = 0.2
            wav[-(spf + 4) :] = 0.3
            expected = trim_end_blip(wav, sr=m.sample_rate)
            self.assertEqual(len(expected) < len(wav), speech_frames in (4, 8))

            def decode(state, codes, start):
                return wav[start * spf : (start + len(codes)) * spf], state

            for interval in (0.08, 0.4, 2.0):
                with (
                    self.subTest(speech_frames=speech_frames, interval=interval),
                    patch.object(Model, "_iter_frames", return_value=iter(frames)),
                    patch.object(type(m.decoder), "decode_chunk", side_effect=decode),
                ):
                    chunks = list(
                        m.generate("Hello.", stream=True, streaming_interval=interval)
                    )
                    joined = np.concatenate([np.asarray(c.audio) for c in chunks])
                    np.testing.assert_array_equal(joined, expected)
                    self.assertEqual(sum(c.token_count for c in chunks), len(frames))
                    self.assertTrue(
                        all(
                            0 < c.samples <= round(interval * m.sample_rate)
                            for c in chunks
                        )
                    )
                    self.assertTrue(chunks[-1].is_final_chunk)
                    self.assertFalse(any(c.is_final_chunk for c in chunks[:-1]))

    def test_streaming_yields_before_eos_and_stops_on_run_on_silence(self):
        m = load(self.model_dir, strict=True)
        spf = m.config.codec.decode_upsample_rate
        frame = np.zeros(m.config.num_code_groups, dtype=np.int16)

        def decode(state, codes, start):
            wav = np.zeros(len(codes) * spf, dtype=np.float32)
            if start == 0:
                wav[:spf] = 0.2
            return wav, state

        def frames(*args):
            yield from (frame for _ in range(100))
            self.fail("Expected run-on silence to stop generation early")

        with (
            patch.object(Model, "_iter_frames", side_effect=frames),
            patch.object(
                type(m.decoder), "decode_chunk", side_effect=decode
            ) as decoder,
        ):
            stream = m.generate(
                "Hello world. " * 23, stream=True, streaming_interval=0.4
            )
            first = next(stream)
            self.assertEqual(decoder.call_count, 1)
            chunks = [first, *stream]
        self.assertEqual({c.segment_idx for c in chunks}, {0, 1})
        self.assertEqual(
            [c.is_final_chunk for c in chunks], [False] * (len(chunks) - 1) + [True]
        )

    def test_only_last_chunk_of_last_utterance_is_final(self):
        # The English front end splits at 276 characters in this configuration.
        text = "Hello world. " * 23
        kwargs = dict(
            text=text, max_tokens=5, min_new_frames=5, streaming_interval=0.16
        )
        chunks = list(self.model.generate(**kwargs, stream=True))
        self.assertEqual({c.segment_idx for c in chunks}, {0, 1})
        self.assertTrue(all(c.is_streaming_chunk for c in chunks))
        self.assertEqual(
            [c.is_final_chunk for c in chunks], [False] * (len(chunks) - 1) + [True]
        )
        whole = list(self.model.generate(**kwargs))
        self.assertEqual(len(whole), 2)
        self.assertFalse(any(c.is_streaming_chunk or c.is_final_chunk for c in whole))

    def test_empty_stream_emits_only_one_final_marker(self):
        chunks = list(
            self.model.generate("Hello world. " * 23, stream=True, max_tokens=0)
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].samples, 0)
        self.assertTrue(chunks[0].is_streaming_chunk and chunks[0].is_final_chunk)

    def test_unknown_voice_and_language_and_style_errors(self):
        with self.assertRaises(ValueError):
            list(self.model.generate(text="Hello", voice="does_not_exist"))
        with self.assertRaises(ValueError):
            list(self.model.generate(text="Hello", voice="nina", lang_code="xx"))
        with self.assertRaises(ValueError):
            list(self.model.generate(text="Hello", voice="nina", style="unknown_style"))
        with self.assertRaises(ValueError):
            list(self.model.generate(text="Hello", voice="nina", pace="slow"))
        with self.assertRaises(ValueError):
            list(self.model.generate(text="Hello", voice="nina", speed=1.2))

    def test_missing_frontend_tsv_falls_back_without_failing(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _build_raw_checkpoint(p, _tiny_config_dict(), include_frontend=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                m = load(p, strict=True)
            self.assertTrue(
                any("en_lexicon.tsv" in str(w.message) for w in caught),
                "Expected warning when frontend/en_lexicon.tsv is missing",
            )
            results = list(
                m.generate(
                    text="Hello Libra.", voice="nina", lang_code="en", max_tokens=4
                )
            )
            self.assertEqual(len(results), 1)
            self.assertGreater(results[0].samples, 0)

    def test_end_run_on_and_trim_end_blip(self):
        sr = 24000
        # 0.96 s (12 exact frames at 12.5 Hz) voiced tone + 4.5 s silence -> 0.96 s + 0.35 s tail
        n_voiced = 12 * int(round(sr / 12.5))
        voiced = (0.2 * np.sin(2 * np.pi * 440 * np.arange(n_voiced) / sr)).astype(
            np.float32
        )
        silence = np.zeros(int(4.5 * sr), dtype=np.float32)
        trimmed = end_run_on(
            np.concatenate([voiced, silence]),
            estimated_frames=20.0,
            sample_rate=sr,
            frame_rate=12.5,
        )
        self.assertEqual(len(trimmed), n_voiced + int(round(0.35 * sr)))
        # Clean voiced audio without trailing silence is unchanged
        np.testing.assert_array_equal(
            end_run_on(voiced, estimated_frames=20.0, sample_rate=sr), voiced
        )

        # End blip: 0.5 s speech + 0.25 s silence + 0.04 s blip -> blip removed, speech identical
        speech = (0.2 * np.sin(2 * np.pi * 300 * np.arange(sr // 2) / sr)).astype(
            np.float32
        )
        gap = np.zeros(int(0.25 * sr), dtype=np.float32)
        blip = 0.3 * np.ones(int(0.04 * sr), dtype=np.float32)
        clip = np.concatenate([speech, gap, blip])
        deblipped = trim_end_blip(clip, sr=sr)
        self.assertLess(len(deblipped), len(speech) + len(gap))
        np.testing.assert_array_equal(deblipped[: len(speech)], speech)
        # Clip without a blip is returned bit-identical
        clean = np.concatenate([speech, gap])
        np.testing.assert_array_equal(trim_end_blip(clean, sr=sr), clean)


if __name__ == "__main__":
    unittest.main()
