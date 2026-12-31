import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest


class _FakeTokenizer:
    sot = 1
    eot = 99
    sot_sequence = (1, 2)
    sot_sequence_including_notimestamps = (1, 2, 3)
    no_speech = None

    def decode(self, tokens):
        return f"token-{tokens[0]}" if tokens else ""


class _FakeModel:
    def __init__(self):
        self.dims = SimpleNamespace(
            n_audio_ctx=3,
            n_audio_state=4,
            n_text_ctx=8,
            n_vocab=120,
        )
        self.tokenizer = _FakeTokenizer()

    def get_tokenizer(self, language, task):
        return self.tokenizer


def _load_whisper_decoding(monkeypatch):
    repo_root = Path(__file__).resolve().parents[3]
    models_dir = repo_root / "mlx_audio" / "stt" / "models"
    whisper_dir = models_dir / "whisper"

    models_pkg = types.ModuleType("mlx_audio.stt.models")
    models_pkg.__path__ = [str(models_dir)]
    whisper_pkg = types.ModuleType("mlx_audio.stt.models.whisper")
    whisper_pkg.__path__ = [str(whisper_dir)]

    monkeypatch.setitem(sys.modules, "mlx_audio.stt.models", models_pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.models.whisper", whisper_pkg)

    module_name = "mlx_audio.stt.models.whisper.decoding"
    spec = importlib.util.spec_from_file_location(
        module_name, whisper_dir / "decoding.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "n_ctx, prefix, prompt, sample_len, expected",
    [
        (8, [10, 11], None, None, (1, 2, 3, 10, 11)),
        (8, [10, 11], None, 5, (1, 2, 3, 10, 11)),
        (8, [10, 11, 12, 13, 14, 15], None, None, (1, 2, 3, 14, 15)),
        (12, "10 11 12", [5, 6], None, (4, 5, 6, 1, 2, 3, 12)),
        (8, "10 11 12", [5, 6, 7, 8], None, (4, 6, 7, 8, 1, 2, 3)),
        (6, [10, 11], [5, 6], None, (4, 5, 6, 1, 2, 3)),
        (8, [10, 11, 12], None, 2, (1, 2, 3, 11, 12)),
        (12, [10, 11, 12], [5, 6, 7, 8], 4, (4, 5, 6, 7, 8, 1, 2, 3, 12)),
    ],
)
def test_prefix_fits_after_prompt_and_start_tokens(
    monkeypatch, n_ctx, prefix, prompt, sample_len, expected
):
    decoding = _load_whisper_decoding(monkeypatch)
    model = _FakeModel()
    model.dims.n_text_ctx = n_ctx
    model.tokenizer.sot_prev = 4
    model.tokenizer.encode = lambda text: [int(token) for token in text.split()]
    options = decoding.DecodingOptions(
        language="en",
        prefix=prefix,
        prompt=prompt,
        sample_len=sample_len,
        suppress_blank=False,
        suppress_tokens=(),
        without_timestamps=True,
    )

    task = decoding.DecodingTask(model, options)
    assert task.initial_tokens == expected


@pytest.mark.parametrize("sample_len", [None, 8])
def test_long_prefix_leaves_room_for_timestamp_and_text(monkeypatch, sample_len):
    decoding = _load_whisper_decoding(monkeypatch)

    class Model(_FakeModel):
        def decoder(self, tokens, audio_features, kv_cache=None):
            # Timestamp rules force 100 on the first step, then text wins.
            logits = mx.full((*tokens.shape, self.dims.n_vocab), -mx.inf)
            logits[..., 100] = 0.0
            logits[..., 7] = 1.0
            return logits, True, None

    model = Model()
    model.tokenizer.sot_prev = 4
    model.tokenizer.timestamp_begin = 100
    model.tokenizer.no_timestamps = None
    result = decoding.decode(
        model,
        mx.zeros((3, 4)),
        language="en",
        prompt=[5],
        prefix=[10, 11, 12, 13],
        sample_len=sample_len,
        suppress_blank=False,
        suppress_tokens=(),
    )

    assert result.tokens == [100, 7, 7, 7]


def test_best_of_expands_tokens_and_audio_features(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)

    mel = mx.arange(24, dtype=mx.float32).reshape(2, 3, 4)
    best_of = 3

    def fake_main_loop(self, audio_features, tokens):
        assert tokens.shape == (6, 3)
        assert tokens.tolist() == [list(self.initial_tokens)] * 6

        expected_audio_features = mx.repeat(mel, best_of, axis=0)
        assert audio_features.shape == expected_audio_features.shape
        assert audio_features.tolist() == expected_audio_features.tolist()

        sampled_tokens = mx.array([[10], [11], [12], [13], [14], [15]])
        tokens = mx.concatenate([tokens, sampled_tokens], axis=-1)
        sum_logprobs = mx.array([0.0, 3.0, 1.0, 0.5, 2.0, 4.0])
        no_speech_probs = mx.arange(tokens.shape[0], dtype=mx.float32)
        return tokens, sum_logprobs, no_speech_probs

    monkeypatch.setattr(decoding.DecodingTask, "_main_loop", fake_main_loop)

    options = decoding.DecodingOptions(
        language="en",
        temperature=0.7,
        best_of=best_of,
        sample_len=1,
        suppress_blank=False,
        suppress_tokens=(),
        without_timestamps=True,
        fp16=False,
    )

    results = decoding.DecodingTask(_FakeModel(), options).run(mel)

    assert [result.tokens for result in results] == [[11], [15]]
    assert [result.text for result in results] == ["token-11", "token-15"]
    assert [result.no_speech_prob for result in results] == [0.0, 3.0]
    assert [result.audio_features.tolist() for result in results] == mel.tolist()


def test_decode_keeps_an_empty_result_in_a_mixed_batch(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)

    class Model(_FakeModel):
        def decoder(self, tokens, audio_features, kv_cache=None):
            logits = mx.full((*tokens.shape, self.dims.n_vocab), -mx.inf)
            logits[:, :, self.tokenizer.eot] = 0.0
            if kv_cache is None:
                logits[1, :, 10] = 1.0
            return logits, True, None

    results = decoding.decode(
        Model(),
        mx.zeros((2, 3, 4)),
        language="en",
        sample_len=2,
        suppress_blank=False,
        suppress_tokens=(),
        without_timestamps=True,
    )

    assert [r.tokens for r in results] == [[], [10]]
    assert [r.text for r in results] == ["", "token-10"]
    assert results[0].avg_logprob == 0.0


def test_rank_empty_and_nonempty_whisper_candidates(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    ranker = decoding.MaximumLikelihoodRanker(length_penalty=None)
    candidates = [[[], [10, 11]], [[], [12]], [[13], [14, 15]]]
    scores = [[-1.0, -1.5], [-0.1, -0.9], [-0.5, -0.9]]

    assert ranker.rank(candidates, scores) == [1, 0, 1]


def test_greedy_decoder_logprobs_broadcast_across_batch(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)

    decoder = decoding.GreedyDecoder(temperature=0.0, eot=99)
    tokens = mx.array([[1, 2], [1, 2], [1, 2]])
    logits = mx.array(
        [
            [0.0, 1.0, 2.0],
            [3.0, 1.0, 0.0],
            [0.0, 5.0, 1.0],
        ]
    )
    sum_logprobs = mx.zeros(3)

    tokens, completed, sum_logprobs = decoder.update(tokens, logits, sum_logprobs)

    assert tokens.tolist() == [[1, 2, 2], [1, 2, 0], [1, 2, 1]]
    assert completed.item() is False
    assert sum_logprobs.shape == (3,)


def test_timestamp_rules_logprobs_broadcast_across_batch(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    tokenizer = SimpleNamespace(timestamp_begin=4, no_timestamps=None)
    logit_filter = decoding.ApplyTimestampRules(
        tokenizer,
        sample_begin=2,
        max_initial_timestamp_index=None,
    )

    logits = mx.zeros((3, 8))
    tokens = mx.array([[1, 2], [1, 2], [1, 2]])

    filtered = logit_filter.apply(logits, tokens)

    assert filtered.shape == logits.shape


def test_timestamp_rules_forbid_decreasing_timestamps(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    # ids 0-3 text, 4 <|notimestamps|>, 5 eot, 6-11 timestamps
    tokenizer = SimpleNamespace(timestamp_begin=6, eot=5, no_timestamps=4)
    logit_filter = decoding.ApplyTimestampRules(
        tokenizer, sample_begin=2, max_initial_timestamp_index=None
    )
    text_wins = mx.array([[10.0] + [0.0] * 11])

    def allowed(tokens):
        row = logit_filter.apply(text_wins, mx.array([tokens])).tolist()[0]
        return [i for i, v in enumerate(row) if v != float("-inf")]

    # 8-9 ends one segment and starts the next at 9: its end comes after 9
    assert allowed([1, 2, 8, 9, 0]) == [0, 1, 2, 3, 5, 10, 11]
    # a segment ended at 8: the next starts at 8 or later; eot is the only
    # text left and the allowed timestamps outweigh it
    assert allowed([1, 2, 0, 8]) == [8, 9, 10, 11]
    # <|0.00|> counts as a timestamp too
    assert allowed([1, 2, 6, 0]) == [0, 1, 2, 3, 5, 7, 8, 9, 10, 11]


def test_timestamp_rules_weigh_only_allowed_timestamps(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    tokenizer = SimpleNamespace(timestamp_begin=6, eot=5, no_timestamps=4)
    logit_filter = decoding.ApplyTimestampRules(
        tokenizer, sample_begin=2, max_initial_timestamp_index=None
    )
    # timestamps together outweigh text, but every one of them is already
    # forbidden after the last timestamp 11, so text must stay allowed
    timestamps_win = mx.array([[0.0] * 6 + [2.0] * 6])

    row = logit_filter.apply(timestamps_win, mx.array([[1, 2, 10, 11, 0]]))

    assert [i for i, v in enumerate(row.tolist()[0]) if v != float("-inf")] == [
        0,
        1,
        2,
        3,
        5,
    ]


def _allowed(row):
    return [i for i, v in enumerate(row) if v != float("-inf")]


def test_timestamp_rules_mask(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    # ids 0-3 text, 4 <|notimestamps|>, 5 eot, 6-9 timestamps
    tokenizer = SimpleNamespace(timestamp_begin=6, eot=5, no_timestamps=4)

    def apply(tokens, logits, max_initial_timestamp_index=None):
        logit_filter = decoding.ApplyTimestampRules(
            tokenizer,
            sample_begin=2,
            max_initial_timestamp_index=max_initial_timestamp_index,
        )
        return logit_filter.apply(mx.array(logits), mx.array(tokens)).tolist()

    text_wins = [10.0] + [0.0] * 9

    # nothing sampled yet: only timestamps up to max_initial_timestamp_index
    assert [_allowed(r) for r in apply([[1, 2]], [text_wins], 1)] == [[6, 7]]

    # a timestamp pair must be followed by text; a lone timestamp by another
    # timestamp or eot; text by anything but <|notimestamps|>
    filtered = apply([[1, 2, 6, 6], [1, 2, 0, 6], [1, 2, 0, 3]], [text_wins] * 3)
    assert [_allowed(r) for r in filtered] == [
        [0, 1, 2, 3, 5],
        [6, 7, 8, 9],
        [0, 1, 2, 3, 5, 6, 7, 8, 9],
    ]
    assert filtered[2] == [10.0, 0.0, 0.0, 0.0, float("-inf")] + [0.0] * 5

    # the first sampled token counts as a pair when it is a timestamp
    assert [_allowed(r) for r in apply([[1, 2, 7]], [text_wins])] == [[0, 1, 2, 3, 5]]

    # timestamps together more likely than any text token: sample a timestamp
    timestamps_win = [0.0] * 6 + [1.0] * 4
    assert [_allowed(r) for r in apply([[1, 2, 0]], [timestamps_win])] == [[6, 7, 8, 9]]

    # each row of a batch is judged on its own logits
    filtered = apply([[1, 2, 0], [1, 2, 0]], [timestamps_win, text_wins])
    assert [_allowed(r) for r in filtered] == [
        [6, 7, 8, 9],
        [0, 1, 2, 3, 5, 6, 7, 8, 9],
    ]


def test_timestamp_rules_return_float32(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    tokenizer = SimpleNamespace(timestamp_begin=6, eot=5, no_timestamps=4)
    logit_filter = decoding.ApplyTimestampRules(
        tokenizer, sample_begin=2, max_initial_timestamp_index=None
    )

    filtered = logit_filter.apply(
        mx.zeros((1, 10), dtype=mx.float16), mx.array([[1, 2, 0]])
    )

    assert filtered.dtype == mx.float32


def test_timestamp_rules_preserve_text_when_timestamp_range_missing(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    logits = mx.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=mx.float16)

    for timestamp_begin in (0, -1, None, 6, 10):
        tokenizer = SimpleNamespace(
            timestamp_begin=timestamp_begin, eot=5, no_timestamps=0
        )
        logit_filter = decoding.ApplyTimestampRules(
            tokenizer, sample_begin=2, max_initial_timestamp_index=1
        )
        for tokens in ([[1, 2]], [[1, 2, 0]], [[1, 2, 0, 3]]):
            filtered = logit_filter.apply(logits, mx.array(tokens))
            assert filtered.dtype == mx.float32
            assert filtered.tolist() == logits.astype(mx.float32).tolist()


def test_missing_timestamps_still_suppress_the_control_token(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    tokenizer = SimpleNamespace(timestamp_begin=6, eot=4, no_timestamps=5)
    logit_filter = decoding.ApplyTimestampRules(tokenizer, 2, None)

    filtered = logit_filter.apply(mx.zeros((1, 6)), mx.array([[1, 2]]))

    assert _allowed(filtered.tolist()[0]) == [0, 1, 2, 3, 4]


def test_timestamp_rules_track_each_batch_row_after_prefix(monkeypatch):
    decoding = _load_whisper_decoding(monkeypatch)
    tokenizer = SimpleNamespace(timestamp_begin=6, eot=5, no_timestamps=4)
    logit_filter = decoding.ApplyTimestampRules(
        tokenizer, sample_begin=2, max_initial_timestamp_index=None
    )
    text_wins = mx.array([[10.0] + [0.0] * 11] * 3)
    # Timestamp 10 in the prefix must not affect any row. Sampled timestamps
    # are tracked independently, including a row with no sampled timestamps.
    tokens = mx.array([[10, 2, 6, 8, 0], [10, 2, 7, 9, 0], [10, 2, 0, 0, 0]])

    filtered = logit_filter.apply(text_wins, tokens)

    assert [_allowed(row) for row in filtered.tolist()] == [
        [0, 1, 2, 3, 5, 9, 10, 11],
        [0, 1, 2, 3, 5, 10, 11],
        [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11],
    ]


@pytest.mark.parametrize(
    "clips, tokens, expected",
    [
        ("0,5,10,15", [5], [(0.0, 5.0), (10.0, 15.0)]),
        ("0,25,30,35", [5], [(0.0, 20.0)]),
        ([0, 5, 21, 25, 30], [5], [(0.0, 5.0)]),
        ([-1, 5, 10], [5], [(0.0, 5.0), (10.0, 20.0)]),
        ("21,30", [5], []),
        # The model can predict 0.38 s even when only 0.15 s precedes padding.
        ("19.85", [100, 5, 119], [(19.85, 20.0)]),
        # A timestamp pair followed by unfinished text also controls the next seek.
        ("1,1.15,1.2,1.3", [100, 5, 119, 119, 6], [(1.0, 1.15), (1.2, 1.3)]),
        ("1,1.2", [100, 5, 106], [(1.0, 1.12)]),
    ],
)
def test_clip_timestamps_decode_only_requested_audio(
    monkeypatch, clips, tokens, expected
):
    result, _ = _decode_clips(monkeypatch, clips, [tokens] * len(expected))

    assert [(s["start"], s["end"]) for s in result.segments] == expected


@pytest.mark.parametrize(
    "completed",
    [
        # The second segment starts exactly at the clip end.
        [100, 5, 110, 110, 6, 119],
        # A gap puts the second start beyond the clip end.
        [100, 5, 106, 112, 6, 119],
        # Both starts are in the padding.
        [111, 5, 115, 115, 6, 119],
    ],
)
def test_clip_preserves_text_and_prompt_when_timestamps_collapse(
    monkeypatch, completed
):
    result, prompts = _decode_clips(monkeypatch, "1,1.2,2,3", [completed, [7]])

    assert result.text == "567"
    assert prompts == [[], completed]
    assert [(s["start"], s["end"], s["text"]) for s in result.segments] == [
        (1.0, 1.2, "56"),
        (2.0, 3.0, "7"),
    ]


def test_clip_merges_only_completed_text_in_padding(monkeypatch):
    # Keep the first boundary, merge the next two segments, and ignore unfinished 8.
    tokens = [100, 5, 105, 105, 6, 112, 112, 7, 118, 118, 8]
    result, prompts = _decode_clips(monkeypatch, "0,0.2,1,2", [tokens, [9]])

    assert prompts == [[], tokens[:-2]]
    assert [(s["start"], s["end"], s["text"]) for s in result.segments] == [
        (0.0, 0.1, "5"),
        (0.1, 0.2, "67"),
        (1.0, 2.0, "9"),
    ]


def _decode_clips(monkeypatch, clips, outputs):
    from mlx_audio.stt.models.whisper.decoding import DecodingResult
    from mlx_audio.stt.models.whisper.whisper import Model, ModelDimensions

    dims = ModelDimensions(
        n_mels=80,
        n_audio_ctx=1500,
        n_audio_state=4,
        n_audio_head=1,
        n_audio_layer=1,
        n_vocab=120,
        n_text_ctx=8,
        n_text_state=4,
        n_text_head=1,
        n_text_layer=1,
    )
    tokenizer = SimpleNamespace(
        eot=99,
        timestamp_begin=100,
        decode=lambda tokens: "".join(str(t) for t in tokens if t < 99),
    )

    prompts = []

    def decode(self, mel, options):
        assert len(prompts) < len(outputs), "decoded past the clip boundary"
        tokens = outputs[len(prompts)]
        prompts.append(options.prompt)
        return DecodingResult(
            audio_features=None,
            language="en",
            tokens=tokens,
            avg_logprob=0.0,
            no_speech_prob=0.0,
            temperature=0.0,
            compression_ratio=1.0,
        )

    monkeypatch.setattr(
        Model, "_prepare_audio", lambda self, audio: (mx.zeros((2000, 80)), 2000)
    )
    monkeypatch.setattr(Model, "get_tokenizer", lambda self, **_: tokenizer)
    monkeypatch.setattr(Model, "decode", decode)

    result = Model(dims).generate(None, language="en", clip_timestamps=clips)
    return result, prompts
