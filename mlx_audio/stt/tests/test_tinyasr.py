"""Offline TinyASR regressions and opt-in reference-pack smoke test."""

import gzip
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_audio import utils
from mlx_audio.stt import load
from mlx_audio.stt.generate import generate_transcription
from mlx_audio.stt.models.tinyasr import Model, ModelConfig
from mlx_audio.stt.models.tinyasr.decoder import GreedyDecoder
from mlx_audio.stt.models.tinyasr.encoder import attention_scores, features
from mlx_audio.stt.models.tinyasr.pack import StackConfig, pack_for_language, read_pack
from mlx_audio.stt.models.tinyasr.tinyasr import timed_words
from mlx_audio.stt.streaming import StreamingSession
from mlx_audio.stt.utils import TINYASR_REPO


def config(zap=False):
    return ModelConfig(
        stacks=[StackConfig(32, 1, 1, 2, 4, 4, 2, 7, 64)],
        languages=["en", "uk"],
        tokens=["<blk>", "▁One", "s", ".", "▁ґ", "▁Два"],
        text={"lang.1.own": "ґ"},
        shared=2,
        lang_size=2,
        first_block_all=True,
        context=6 if zap else 2,
        conv2=4 if zap else 0,
        zapformer=zap,
        lang_dec=zap,
        lstm=not zap,
        durations=5,
        chunk=8,
        left_context=16,
    )


@pytest.mark.parametrize(
    "code,pack",
    [
        ("en", "en-ru-uk"),
        ("ES", "en-es-it-pt"),
        ("zh-Hant", "zh"),
        ("fa", "fa"),
        ("uz-Cyrl", "uz"),
        ("bn", "bn"),
        ("nn", "nl-sv-no-da-is-af"),
    ],
)
def test_pack_selection(code, pack):
    assert pack_for_language(code) == pack


def test_language_restrictions():
    cfg = config()
    assert cfg.token_ids(0) == [0, 1, 2, 3]
    assert cfg.token_ids(1) == list(range(6))
    cfg.first_block_all = False
    assert cfg.token_ids(1) == [0, 1, 4, 5]
    cfg.lang_size, cfg.shared = 0, 6
    assert cfg.token_ids(0) == [0, 1, 2, 3, 5]
    cfg.languages = ["en", "uz-Latn", "uz-Cyrl"]
    assert cfg.language_id("uz") == 1
    assert cfg.language_id("uz_cyrl") == 2
    with pytest.raises(ValueError, match="supports"):
        cfg.language_id("de")
    with pytest.raises(ValueError, match="No TinyASR pack"):
        pack_for_language("auto")


def test_selective_download_and_generic_loader(monkeypatch, tmp_path):
    calls = []

    def download(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs))
        return tmp_path / "test.tzf.gz"

    monkeypatch.setattr(
        "mlx_audio.stt.models.tinyasr.tinyasr.hf_hub_download", download
    )
    monkeypatch.setattr(
        utils, "snapshot_download", lambda *a, **kw: pytest.fail("full snapshot")
    )
    with pytest.raises(FileNotFoundError):
        load(TINYASR_REPO, language="de", revision="abc", force_download=True)
    with pytest.raises(FileNotFoundError):
        utils.load_model(TINYASR_REPO)
    with pytest.raises(FileNotFoundError):
        generate_transcription(
            TINYASR_REPO, "audio.wav", output_path="-", language="ja"
        )
    assert calls[0] == (
        TINYASR_REPO,
        "models/fr-de.tzf.gz",
        {"revision": "abc", "force_download": True},
    )
    assert [c[1] for c in calls[1:]] == ["models/en-ru-uk.tzf.gz", "models/ja.tzf.gz"]
    with pytest.raises(ValueError, match="Unknown TinyASR pack"):
        load(TINYASR_REPO, pack="../invalid")


def test_read_quantized_pack(tmp_path):
    # One row each of native int4, signed int8 and a padded convolution kernel.
    buf = bytearray(b"TZF7")

    def put(fmt, *args):
        buf.extend(struct.pack("<" + fmt, *args))

    def string(s):
        data = s.encode()
        put("H", len(data))
        buf.extend(data)

    def aligned(data):
        buf.extend(bytes(-len(buf) % 4))
        buf.extend(data)

    cfg = {
        "n_stacks": 1,
        "encoder_dim.0": 32,
        "num_encoder_layers.0": 1,
        "downsampling_factor.0": 1,
        "num_heads.0": 2,
        "query_head_dim.0": 4,
        "value_head_dim.0": 4,
        "pos_head_dim.0": 2,
        "cnn_module_kernel.0": 7,
        "shared": 2,
        "lang_size": 0,
        "n_langs": 1,
        "context": 2,
        "chunk": 16,
        "left_context": 128,
    }
    put("I", len(cfg))
    for name, value in cfg.items():
        string(name)
        put("i", value)
    put("I", 1)
    string("lang.0")
    string("ja")
    put("I", 3)
    for name, bits, width, codes in [
        ("a.weight", 4, 64, bytes([0xA7]) * 32),
        ("b.weight", 8, 128, bytes([0xFE, 0x03]) * 64),
        ("c.weight", 4, 3, bytes([0xA7]) * 32),
    ]:
        string(name)
        put("BBIIBIB", 1, 2, 1, width, bits, max(64, width), 1)
        aligned(codes)
        aligned(struct.pack("<e", 0.5))
    put("I", 2)
    string("<blk>")
    string("▁こんにちは")
    path = tmp_path / "test.tzf.gz"
    path.write_bytes(gzip.compress(buf))
    parsed, weights = read_pack(path)
    assert parsed.languages == ["ja"]
    assert parsed.tokens[1] == "▁こんにちは"
    for prefix, bits, expected in [("a", 4, [-0.5, 1]), ("b", 8, [-1, 1.5])]:
        assert weights[prefix + ".weight"].dtype == mx.uint32
        value = mx.dequantize(
            weights[prefix + ".weight"],
            weights[prefix + ".scales"],
            weights[prefix + ".biases"],
            group_size=64,
            bits=bits,
        )
        assert value.tolist()[0] == expected * (value.shape[1] // 2)
    assert weights["c.weight"].tolist() == [[-0.5, 1, -0.5]]
    path.write_bytes(gzip.compress(buf[:-1]))
    with pytest.raises(ValueError, match="Truncated"):
        read_pack(path)


def test_relative_positions_with_past_keys():
    cfg = StackConfig(1, 1, 1, 1, 1, 1, 1, 3, 4)
    cache = {"key": mx.zeros((3, 1))}
    scores = attention_scores(
        mx.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        mx.arange(-4, 2, dtype=mx.float32)[:, None],
        cfg,
        cache=cache,
        left=3,
    )
    assert scores.tolist() == [[[-3, -2, -1, 0, 1], [-4, -3, -2, -1, 0]]]
    assert cache["key"].shape == (3, 1)


def test_greedy_blank_runs_preserve_lstm_and_carry_duration():
    calls = []

    def decoder(context, state):
        calls.append((context.tolist(), state))
        return mx.zeros((1, 1)), len(calls)

    decoder.context = 2

    class Joiner:
        encoder_proj = decoder_proj = staticmethod(lambda x: x)

        def __call__(self, encoded, pred, ids):
            # A strong preference for duration zero must still advance on blanks.
            return mx.concatenate([-encoded, encoded], axis=1), mx.broadcast_to(
                mx.array([5, 0, 3]), (len(encoded), 3)
            )

    model = SimpleNamespace(
        config=SimpleNamespace(token_ids=lambda lang: [0, 1]),
        decoder=decoder,
        joiner=Joiner(),
        language_vector=lambda lang: 0,
    )
    search = GreedyDecoder(model, 0)
    first = list(search.steps(-mx.ones((11, 1))))
    assert first == [(0, i) for i in range(0, 11, 2)]
    assert calls == [([[0, 0]], None)]
    second = list(search.steps(mx.ones((2, 1))))
    assert second == [(1, 1)] * 5
    assert len(calls) == 5
    assert calls[1] == ([[0, 1]], 1)


def test_words_and_controls():
    cfg = config()
    cfg.tokens += ["<unused>"] * 6 + ['"']
    words = timed_words(
        [(1, 10), (2, 12), (3, 20), (12, 21), (5, 22)], cfg, 1, 1.0, 2.0
    )
    assert [w["word"] for w in words] == ["Ones.", "Два"]
    assert words[0]["start"] == pytest.approx(1.08)
    assert words[0]["end"] == pytest.approx(1.2)
    assert words[1]["start"] >= words[0]["end"]


def test_rnnt_limits_and_language_mask():
    cfg = config()
    cfg.lstm = False
    cfg.durations = 0
    model = Model(cfg)
    out = model.joiner.output_linear
    out.weight = mx.zeros_like(out.weight)
    out.bias = mx.array([0.0, 20.0, 0.0, 0.0, 0.0, 40.0])
    encoded = mx.zeros((2, 32))
    # RNN-T permits three symbols per frame in greedy mode, one in beam search.
    assert model.decode(encoded, 0) == [(1, 0)] * 3 + [(1, 1)] * 3
    assert model.decode(encoded, 1, beam_size=2) == [(5, 0), (5, 1)]


def test_chunk_offsets_and_token_budget(monkeypatch):
    model = Model(config())
    limits = []

    def decode(encoded, lang, max_tokens, beam_size):
        limits.append(max_tokens)
        return [(1, 10)]

    monkeypatch.setattr(model, "decode", decode)
    # A quiet window at 0.85 s separates two chunks.
    x = mx.concatenate([mx.ones(13600), mx.zeros(1600), mx.ones(13600)])
    result = model.generate(x, chunk_duration=1, max_tokens=2)
    assert result.text == "One One"
    assert limits == [2, 1]
    assert result.segments[1]["start"] == pytest.approx(0.93)
    assert result.total_tokens == result.prompt_tokens + 2


@pytest.mark.parametrize("zap", [False, True])
def test_encoder_generate_and_session(zap):
    m = Model(config(zap))
    # Deterministic nonblank output with two frames per token.
    for layer, bias in [
        (m.joiner.output_linear, [0.0, 20.0, 0.0, 0.0, 0.0, 0.0]),
        (m.joiner.duration_linear, [0.0, 0.0, 20.0, 0.0, 0.0]),
    ]:
        layer.weight = mx.zeros_like(layer.weight)
        layer.bias = mx.array(bias)
    x = mx.sin(mx.arange(16000) * 0.16)
    f = features(x)
    assert f.shape == (100, 80)
    e = m(f)
    assert e.shape == (23, 64 if zap else 32)
    assert mx.all(mx.isfinite(e)).item()
    assert m.generate(mx.zeros((16000,))).text == ""
    assert m.generate(x[:800]).text == ""
    for beam in [1, 2]:
        output = m.generate(x, beam_size=beam, max_tokens=3)
        assert output.language == "en"
        assert output.text == "One One One"
        assert output.generation_tokens == 3
    session = m.create_streaming_session()
    assert isinstance(session, StreamingSession)
    session.feed(np.array(x))
    assert session.step(max_decode_tokens=1) == ["One"]
    session.close()
    while not session.done:
        session.step()
    assert session.step() == []
    with pytest.raises(RuntimeError):
        session.feed(np.zeros(10))
    assert "".join(m.generate(x, stream=True, max_tokens=3)) == "One One One"


@pytest.mark.requires_weights
def test_reference_english_pack():
    path = os.environ.get("TINYASR_EN_PACK")
    if not path:
        pytest.skip("Set TINYASR_EN_PACK to the en-ru-uk.tzf.gz pack")
    audio = Path(__file__).resolve().parents[3] / "examples/voice_prompts/en_man.wav"
    model = load(Path(path), strict=True)
    for beam in [1, 4]:
        output = model.generate(audio, beam_size=beam)
        assert output.text.startswith("The radio quietly played a familiar song.")
        assert output.text.endswith("door clicked shut.")
        assert output.segments[0]["words"][0]["word"] == "The"
    assert "".join(model.generate(audio, stream=True)).startswith(
        "The radio quietly played"
    )
