import json
from dataclasses import asdict
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from tokenizers import Tokenizer, decoders, models

from mlx_audio.convert import build_quant_predicate
from mlx_audio.stt.models.cohere_asr_v2 import (
    Model,
    ModelConfig,
    copy_supporting_files,
    load_source_weights,
)
from mlx_audio.stt.models.cohere_asr_v2.alignment import (
    ReferenceAligner,
    WordAligner,
    ctc_spans,
)
from mlx_audio.stt.utils import MODEL_REMAPPING
from mlx_audio.utils import get_model_class


def tiny_config():
    shared = dict(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=24,
        attention_bias=False,
        mlp_bias=True,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000.0},
    )
    encoder = dict(
        shared,
        conv_kernel_size=3,
        convolution_bias=True,
        subsampling_factor=4,
        subsampling_conv_channels=4,
        subsampling_conv_kernel_size=3,
        subsampling_conv_stride=2,
        num_mel_bins=8,
    )
    decoder = dict(
        shared, encoder_hidden_size=16, vocab_size=32, num_key_value_heads=1, head_dim=8
    )
    return ModelConfig(encoder, decoder, vocab_size=32)


def test_v2_config_wins_over_v1_directory_name():
    module, kind = get_model_class(
        "cohere_asr_v2", ["cohere_asr", "nano"], "stt", MODEL_REMAPPING
    )
    assert kind == "cohere_asr_v2"
    assert module.Model is Model


def test_converted_weights_reload_without_remapping():
    model = Model(tiny_config())
    weights = dict(tree_flatten(model.parameters()))
    reloaded = Model(tiny_config())
    reloaded.load_weights(list(reloaded.sanitize(weights).items()), strict=True)
    assert all(
        np.array_equal(np.array(v), np.array(weights[k]))
        for k, v in tree_flatten(reloaded.parameters())
    )


def test_cached_decoder_matches_full_sequence():
    # CPU float32 isolates cache semantics from Metal GEMM/GEMV rounding.
    with mx.stream(mx.cpu):
        mx.random.seed(2)
        model = Model(tiny_config())
        model.eval()
        memory = mx.random.normal((1, 5, 16))
        valid = mx.array([[True, True, True, False, False]])
        ids = mx.array([[2, 4, 6, 8]])
        full = model.decode(ids, memory, valid, model.make_cache())
        cache = model.make_cache()
        prefix = model.decode(ids[:, :3], memory, valid, cache)
        step = model.decode(ids[:, 3:], memory, valid, cache)
        np.testing.assert_allclose(
            np.array(prefix), np.array(full[:, :3]), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            np.array(step), np.array(full[:, 3:]), atol=1e-5, rtol=1e-5
        )


@pytest.mark.parametrize(
    "budget, eos, expected",
    [(0, 3, []), (1, 3, [1]), (3, 4, [1, 2, 3]), (8, 3, [1, 2]), (8, 1, [])],
)
def test_chunk_decode_stops_at_eos_or_budget(monkeypatch, budget, eos, expected):
    model = Model(tiny_config())
    model.config.eos_token_id = eos
    prompt = [8, 9]
    inputs = []

    def decode(self, ids, memory, valid, cache):
        inputs.append(ids[0].tolist())
        logits = mx.zeros((1, ids.shape[1], self.config.vocab_size))
        logits[0, -1, len(inputs)] = 1
        return logits

    monkeypatch.setattr(Model, "decode", decode)
    assert model._decode_chunk(prompt, None, None, budget) == expected
    assert min(budget, eos) <= len(inputs) <= min(budget, eos + 1)
    if inputs:
        assert inputs[0] == prompt
        assert inputs[1:] == [[i] for i in range(1, len(inputs))]


def test_ctc_alignment_requires_blank_between_repeated_labels():
    logits = np.full((5, 3), -10.0)
    logits[np.arange(5), [2, 0, 2, 0, 2]] = 10.0
    assert ctc_spans(logits, [0, 0], blank=2) == [(1, 2), (3, 4)]
    with pytest.raises(ValueError, match="Not enough"):
        ctc_spans(logits[:2], [0, 0], blank=2)


def test_ctc_split_matches_explicit_frame_repetition():
    # The middle frame must cover both inner labels, leaving two steps per outer label.
    logits = np.array(
        [[9, 0, 0, 0, 0], [0, 8, 7, 0, 0], [0, 0, 0, 9, 0]], dtype=np.float32
    )
    labels = [0, 1, 2, 3]
    expected = ctc_spans(np.repeat(logits, 2, axis=0), labels, blank=4)
    assert ctc_spans(logits, labels, blank=4, split=2) == expected


@pytest.fixture
def byte_aligner():
    vocab = {f"<0x{byte:02X}>": byte for byte in range(256)}
    tokenizer = Tokenizer(models.BPE(vocab, [], byte_fallback=True))
    tokenizer.decoder = decoders.ByteFallback()
    return WordAligner(tokenizer)


@pytest.mark.parametrize("language", ["ja", "zh"])
@pytest.mark.parametrize("frames, midpoint", [(6, 0.24), (3, 0.12)])
def test_word_timestamps_for_byte_fallback(byte_aligner, language, frames, midpoint):
    # Six byte labels exactly fill six frames, or three frames split in two.
    logits = np.zeros((frames, len(byte_aligner.vocab) + 1))
    length = frames * 8
    words = byte_aligner.align("捨顺", language, logits, np.zeros((length, 2)), length)
    assert [(w["word"], w["start"], w["end"]) for w in words] == [
        ("捨", 0.0, midpoint),
        ("顺", midpoint, 2 * midpoint),
    ]


@pytest.mark.parametrize("language", ["ja", "zh", "auto", None])
def test_reference_aligner_decodes_each_fallback_character(byte_aligner, language):
    aligner = ReferenceAligner(byte_aligner.tokenizer)
    chunk = {
        "text": "捨顺",
        "ctc": np.zeros((3, aligner.blank + 1)),
        "boundary": np.zeros((24, 2)),
        "offset": 0.0,
        "length": 24,
    }
    timed, missed, error = aligner.align_across(None, language, [chunk])
    assert timed == [("捨", 0.0, 0.12), ("顺", 0.12, 0.24)]
    assert not missed and error is None


def test_byte_fallback_needs_blank_between_repeated_bytes(byte_aligner):
    # 𠀀 ends in two 0x80 bytes, so four labels need five CTC steps.
    logits = np.zeros((4, len(byte_aligner.vocab) + 1))
    scores = np.zeros((32, 2))
    words = byte_aligner.align("𠀀", "zh", logits, scores, 32)
    assert [w["word"] for w in words] == ["𠀀"]
    with pytest.warns(UserWarning, match="Not enough"):
        assert byte_aligner.align("𠀀", "zh", logits, scores, 16) == []


def test_short_segment_keeps_ctc_times_when_boundaries_do_not_fit(byte_aligner):
    # Four words cannot each last 60 ms in 230 ms.
    logits = np.zeros((3, len(byte_aligner.vocab) + 1))
    words = byte_aligner.align("捨abc", "ja", logits, np.zeros((23, 2)), 23, offset=1)
    assert [(w["start"], w["end"]) for w in words] == [
        (1.0, 1.12),
        (1.12, 1.16),
        (1.16, 1.2),
        (1.2, 1.23),
    ]
    # The last word would start in padding at 200 ms.
    with pytest.warns(UserWarning, match="padding"):
        assert byte_aligner.align("捨abc", "ja", logits, np.zeros((20, 2)), 20) == []


@pytest.mark.parametrize("boundary_layer", [18, 24])
def test_released_alignment_config(boundary_layer):
    config = asdict(tiny_config())
    config["alignment_head_config"] = {
        "model_type": "cohere_asr_v2_alignment_head",
        "word_timestamp_layer": 8,
        "vocab_size": 14965,
        "word_boundary_layer": boundary_layer,
        "hidden_size": 256,
        "kernel_size": 5,
        "word_boundary_dilations": [1, 2, 4, 8],
        "word_boundary_window_frames": 32,
        "word_boundary_penalty": 0.08,
        "word_boundary_min_duration_frames": 4,
    }
    parsed = ModelConfig.from_dict(config)
    assert parsed.word_timestamp_layer == 8
    assert parsed.word_timestamp_vocab_size == 14965
    assert parsed.word_boundary_layer == boundary_layer
    assert parsed.word_boundary_hidden_size == 256
    assert parsed.word_boundary_window_frames == 32
    assert parsed.word_boundary_penalty == 0.08
    assert parsed.word_boundary_min_duration_frames == 4


def test_word_timestamps_are_assigned_to_nearest_segment():
    from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import _assign_timed_words

    segments = [
        {"start": 0.0, "end": 0.24, "text": "first"},
        {"start": 0.245, "end": 0.49, "text": "second"},
        {"start": 0.49, "end": 0.7, "text": ""},
    ]
    _assign_timed_words(segments, [("edge", 0.245, 0.27), ("shared", 0.49, 0.55)])
    assert segments[0]["words"] == []
    assert segments[1]["words"] == [
        {"word": "edge", "text": "edge", "start": 0.24, "end": 0.27}
    ]
    assert [word["word"] for word in segments[2]["words"]] == ["shared"]


@pytest.mark.parametrize("sharded", [False, True])
def test_weight_loader_excludes_fp8_calibration(tmp_path, sharded):
    if sharded:
        mx.save_safetensors(
            str(tmp_path / "model-00001-of-00002.safetensors"), {"a": mx.ones(2)}
        )
        mx.save_safetensors(
            str(tmp_path / "model-00002-of-00002.safetensors"), {"b": mx.zeros(2)}
        )
    else:
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"), {"a": mx.ones(2), "b": mx.zeros(2)}
        )
    mx.save_safetensors(
        str(tmp_path / "fp8_scales.safetensors"), {"calibration": mx.ones(1)}
    )
    assert set(load_source_weights(tmp_path)) == {"a", "b"}


def test_copy_supporting_files_preserves_alignment_tokenizer(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    tokenizer = source / "alignment_tokenizer" / "tokenizer.json"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_text('{"alignment": true}')

    copy_supporting_files(source, destination)

    assert (destination / "alignment_tokenizer" / "tokenizer.json").read_text() == (
        '{"alignment": true}'
    )


def test_post_load_hook_loads_alignment_tokenizer(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    alignment_dir = tmp_path / "alignment_tokenizer"
    alignment_dir.mkdir()
    Tokenizer(models.WordLevel({"[UNK]": 0, "▁": 1}, unk_token="[UNK]")).save(
        str(alignment_dir / "tokenizer.json")
    )
    settings = {
        "word_boundary_window_frames": 32,
        "word_boundary_min_duration_frames": 4,
        "word_boundary_penalty": 0.08,
    }
    (tmp_path / "processor_config.json").write_text(json.dumps(settings))
    model = SimpleNamespace(
        config=tiny_config(), _frontend=SimpleNamespace(config=SimpleNamespace())
    )

    Model.post_load_hook(model, tmp_path)

    assert model._alignment_tokenizer.token_to_id("▁") == 1
    for key, value in settings.items():
        assert getattr(model.config, key) == value


def test_source_alignment_weights_and_quantized_reload():
    config = tiny_config()
    for subconfig in (config.encoder_config, config.decoder_config):
        subconfig.update(hidden_size=64, intermediate_size=128)
    config.encoder_config["subsampling_conv_channels"] = 32
    config.decoder_config.update(encoder_hidden_size=64, head_dim=32)
    config.word_timestamp_layer = 0
    config.word_timestamp_vocab_size = 12
    config.word_boundary_layer = 1
    config.word_boundary_hidden_size = 64
    model = Model(config)
    timestamp = mx.random.normal((12, 64, 1)).astype(mx.bfloat16)
    boundary = mx.random.normal((64, 8, 5)).astype(mx.bfloat16)
    sanitized = model.sanitize(
        {
            "aux_ctc.heads.0.net.1.weight": timestamp,
            "aux_ctc.boundary_head.mel_proj.weight": boundary,
            "preprocessor.featurizer.fb": mx.zeros((8, 8)),
            "encoder.layers.0.conv.batch_norm.num_batches_tracked": mx.array(0),
        }
    )
    assert set(sanitized) == {
        "word_timestamp_head.0.weight",
        "word_boundary_head.mel_projection.weight",
    }
    np.testing.assert_array_equal(
        np.array(sanitized["word_timestamp_head.0.weight"]),
        np.array(timestamp.transpose(0, 2, 1).astype(mx.float32)),
    )
    assert all(value.dtype == mx.float32 for value in sanitized.values())
    model.load_weights(list(sanitized.items()), strict=False)
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=build_quant_predicate(model),
    )
    weights = dict(tree_flatten(model.parameters()))
    reloaded = Model(config)
    nn.quantize(
        reloaded,
        group_size=64,
        bits=4,
        class_predicate=build_quant_predicate(reloaded),
    )
    reloaded.load_weights(list(reloaded.sanitize(weights).items()), strict=True)
    assert isinstance(reloaded.model["decoder"].embed_tokens, nn.QuantizedEmbedding)
    assert type(reloaded.word_boundary_head.encoder_projection) is nn.Linear
    assert reloaded.word_boundary_head.encoder_projection.weight.dtype == mx.float32
    assert reloaded.word_timestamp_head[0].weight.dtype == mx.float32
    for name, value in tree_flatten(reloaded.parameters()):
        np.testing.assert_array_equal(np.array(value), np.array(weights[name]))


def test_alignment_empty_or_insufficient_audio():
    assert ctc_spans(np.empty((0, 3)), [], blank=2) == []
    with pytest.raises(ValueError, match="Not enough"):
        ctc_spans(np.empty((0, 3)), [0], blank=2)


def test_word_timestamps_require_alignment_heads():
    with pytest.raises(ValueError, match="word timestamp heads"):
        Model(tiny_config()).generate(mx.zeros(16000), word_timestamps=True)


@pytest.mark.parametrize("valid_frames", [0, 4])
def test_long_audio_aligns_each_chunk_before_decoding_next(monkeypatch, valid_frames):
    from mlx_audio.stt.models.cohere_asr_v2 import cohere_asr_v2

    events = []

    class Frontend:
        config = SimpleNamespace(sample_rate=16000, hop_length=160)

        def _normalize_waveform(self, x):
            return x

        def __call__(self, waveforms):
            events.append("features")
            return mx.zeros((1, 4, 8)), mx.array([valid_frames])

    config = tiny_config()
    config.word_timestamp_layer = 0
    config.word_boundary_layer = 1
    config.word_timestamp_vocab_size = 3
    config.word_boundary_hidden_size = 32
    model = Model(config)
    model.eval()
    model._frontend = Frontend()
    # A legacy conversion has only the decoder tokenizer.
    model._tokenizer = Tokenizer(models.WordLevel({"hello": 0}, unk_token="hello"))
    monkeypatch.setattr(Model, "decode", lambda *args: mx.zeros((1, 1, 32)))
    monkeypatch.setattr(cohere_asr_v2, "_MAX_ALIGNMENT_BYTES", 1)
    original = ReferenceAligner.align_across

    def record_alignment(self, text, language, chunks):
        events.append("align")
        assert len(chunks) == 1
        return original(self, text, language, chunks)

    monkeypatch.setattr(ReferenceAligner, "align_across", record_alignment)
    monkeypatch.setattr(mx, "clear_cache", lambda: events.append("clear"))

    # Two repeated labels require three CTC steps. At most one frame is valid.
    # Two minima tie and the final 100 ms window is outside the search range.
    audio = mx.ones(36 * 16000)
    audio[31 * 16000 : 31 * 16000 + 1600] = 0.5
    audio[33 * 16000 : 33 * 16000 + 1600] = 0.5
    audio[35 * 16000 - 1600 : 35 * 16000] = 0
    result = model.generate(audio, word_timestamps=True, max_tokens=2)
    assert [(s["start"], s["end"]) for s in result.segments] == [(0, 31), (31, 36)]
    assert events == ["features", "align", "clear"] * 2
    assert result.text == "hello hello hello hello"
    assert result.unaligned_words == [{"text": "hello", "index": i} for i in range(4)]
    assert "too few" in result.alignment_error
