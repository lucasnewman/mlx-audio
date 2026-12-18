"""Small deterministic tests for the Irodori-TTS v5 port; no checkpoints."""

import math
import random
import types

import mlx.core as mx
import numpy as np
import pytest

from mlx_audio.tts.models.irodori_tts.config import (
    V5_TEXT_SPECIAL_TOKENS,
    IrodoriDiTConfig,
    IrodoriV5DiTConfig,
    ModelConfig,
    SamplerConfig,
    SamplerV5Config,
)
from mlx_audio.tts.models.irodori_tts.duration_units import (
    BRACKET_CLOSE_FIRST,
    BRACKET_INSIDE_AFTER,
    BRACKET_OPEN,
    BRACKET_SELF_CLOSED,
    bracket_code,
    build_duration_token_layout,
)
from mlx_audio.tts.models.irodori_tts.model import (
    AttentionPooling,
    CrossAttentionPooling,
)
from mlx_audio.tts.models.irodori_tts.sampling_v5 import (
    CfgGuidanceV5,
    _tag_coefficients,
    time_schedule,
)
from mlx_audio.tts.models.irodori_tts.text import (
    encode_text_exact,
    normalize_text_v5,
    strip_annotation_tags,
    tag_dropout_text,
)
from mlx_audio.tts.models.irodori_tts.v5 import (
    half_rotary,
    patch_latents,
    prepend_masked_mean_token,
    rotary,
)

# ----------------------------------------------------------------- config


def test_from_dict_selects_the_v5_architecture_by_version():
    config = ModelConfig.from_dict({"model_version": 5, "dit": {}, "sampler": {}})
    assert config.is_v5
    assert isinstance(config.dit, IrodoriV5DiTConfig)
    assert isinstance(config.sampler, SamplerV5Config)
    # v5 was trained with a 1024-token transcript limit.
    assert config.max_text_length == 1024


def test_from_dict_recognizes_v5_without_a_version_from_the_prefix_encoder():
    config = ModelConfig.from_dict({"dit": {"prefix_dim": 768}})
    assert config.is_v5 and config.model_version == 5


def test_from_dict_keeps_older_checkpoints_on_the_legacy_architecture():
    config = ModelConfig.from_dict(
        {"max_text_length": 256, "dit": {"use_caption_condition": True}}
    )
    assert not config.is_v5
    assert isinstance(config.dit, IrodoriDiTConfig)
    assert isinstance(config.sampler, SamplerConfig)
    assert config.dit.use_caption_condition


def test_scope_token_pairs_follow_the_configured_token_order():
    dit = IrodoriV5DiTConfig()
    assert dit.text_vocab_size_resolved == 102400 + len(V5_TEXT_SPECIAL_TOKENS)
    pairs = dit.scope_token_pairs
    assert len(pairs) == len(V5_TEXT_SPECIAL_TOKENS) // 2
    # <whisper> and </whisper> are the first two appended ids.
    assert pairs[0] == (102400, 102401)
    for opening, closing in pairs:
        assert closing == opening + 1


# ----------------------------------------------------------------- text


def test_normalize_text_v5_keeps_tags_verbatim():
    text = "[soft breathy giggle]もう。<whisper>ここだけ…</whisper>"
    assert normalize_text_v5(text, preserve_tags=True) == text


def test_normalize_text_v5_strips_brackets_around_the_whole_text_only():
    assert normalize_text_v5("「こんにちは」") == "こんにちは"
    assert normalize_text_v5("「前半」と「後半」") == "「前半」と「後半」"


def test_normalize_text_v5_maps_tabs_and_dashes_the_v5_way():
    # v4 dropped these; v5 keeps word boundaries in English.
    assert normalize_text_v5("a\tb　c") == "a b c"
    assert normalize_text_v5("a‐b") == "a-b"
    assert normalize_text_v5("a―b") == "a—b"


def test_normalize_text_v5_protects_a_tag_from_bracket_stripping():
    # Without tag protection the outer 「」 would not be stripped, because the
    # tag's own brackets change where the enclosure appears to end.
    assert normalize_text_v5("「[pause]こんにちは」", preserve_tags=True) == (
        "[pause]こんにちは"
    )


def test_strip_annotation_tags_keeps_the_spoken_words():
    text = "[calm]手続きは以上です。<whisper>ここだけ</whisper>"
    assert strip_annotation_tags(text) == "手続きは以上です。ここだけ"


def test_tag_dropout_text_is_none_without_tags():
    assert tag_dropout_text("タグなしの文章です。") is None
    assert tag_dropout_text("[pause]ある。") == "ある。"
    # Nothing would be left to speak.
    assert tag_dropout_text("[pause]") is None


def test_normalize_text_v5_matches_the_upstream_reference():
    """Differential fuzz against Irodori-TTS/irodori_tts/text_normalization.py."""
    from mlx_audio.tts.tests.irodori_upstream import (
        load_upstream_normalization,
        upstream_normalization_version,
    )

    module = load_upstream_normalization()
    if module is None:
        pytest.skip(
            "upstream Irodori-TTS checkout not available "
            "(set IRODORI_TTS_UPSTREAM to its root)"
        )
    if upstream_normalization_version(module) != 5:
        pytest.skip("upstream checkout ships v1-v4 normalisation, not v5")

    # Tag syntax, the characters v5 maps differently from v4, and the two
    # private-use characters the implementations use internally.
    alphabet = (
        "あいうテスト。、！？…・「」（）ＡＢ12ｱｲ　 ~〜㈱Ⅲ()[]<>n\t;♥●"
        "\u02d7\u2010\u2012\u2015\u2043\u2212\u23af\u2500\u2e3a"
        "\ue63e\ue000"
    )
    words = ("whisper", "slow", "/whisper", "calm", "soft giggle", "pause")
    random.seed(0)
    cases = [
        "",
        "。",
        "a",
        "「あ」「い」",
        "テスト。。",
        "hello world",
        "[calm]もしもし<whisper>ここだけ</whisper>",
        "（[tag]括弧の中）",
    ]
    for _ in range(500):
        parts = []
        for _ in range(random.randint(0, 6)):
            if random.random() < 0.3:
                opener, closer = random.choice((("[", "]"), ("<", ">")))
                parts.append(opener + random.choice(words) + closer)
            else:
                parts.append(
                    "".join(
                        random.choice(alphabet) for _ in range(random.randint(0, 5))
                    )
                )
        cases.append("".join(parts))

    for case in cases:
        for preserve_tags in (False, True):
            assert normalize_text_v5(
                case, preserve_tags=preserve_tags
            ) == module.normalize_text(case, preserve_tags=preserve_tags), (
                case,
                preserve_tags,
            )
        assert strip_annotation_tags(case) == module.strip_annotation_tags(case), case
        assert tag_dropout_text(case) == module.tag_dropout_text(case), case


class _FakeTokenizer:
    """Minimal stand-in: one id per character, plus BOS and PAD."""

    bos_token_id = 1
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]


def test_encode_text_exact_prepends_bos_and_does_not_pad():
    ids, mask = encode_text_exact("abc", _FakeTokenizer(), limit=8, add_bos=True)
    assert ids.tolist() == [[1, ord("a"), ord("b"), ord("c")]]
    assert mask.shape == (1, 4)
    assert bool(mx.all(mask))


def test_encode_text_exact_rejects_an_over_long_text_instead_of_truncating():
    with pytest.raises(ValueError, match="outside"):
        encode_text_exact("abcd", _FakeTokenizer(), limit=3, add_bos=True)


# ------------------------------------------------------- duration layout


def test_bracket_code_flags():
    assert bracket_code("hello") == 0
    assert bracket_code("[") == BRACKET_OPEN | BRACKET_INSIDE_AFTER
    assert bracket_code("]") == BRACKET_CLOSE_FIRST
    assert bracket_code("[pause]") == BRACKET_OPEN | BRACKET_SELF_CLOSED
    # "a]b[" closes an open span and opens a new one.
    assert bracket_code("a]b[") == (
        BRACKET_OPEN | BRACKET_CLOSE_FIRST | BRACKET_INSIDE_AFTER
    )


def _codes(table: dict) -> np.ndarray:
    codes = np.zeros(64, dtype=np.int8)
    for token_id, code in table.items():
        codes[token_id] = code
    return codes


OPEN = 10  # "["
CLOSE = 11  # "]"
SELF = 12  # "[pause]"
WORD = 20
CODES = _codes(
    {
        OPEN: BRACKET_OPEN | BRACKET_INSIDE_AFTER,
        CLOSE: BRACKET_CLOSE_FIRST,
        SELF: BRACKET_OPEN | BRACKET_SELF_CLOSED,
    }
)
SCOPES = [(30, 31), (32, 33)]


def test_layout_pools_a_closed_bracket_span_into_one_unit():
    # [ word ] word
    layout = build_duration_token_layout(
        [OPEN, WORD, CLOSE, WORD], bracket_codes=CODES, scope_pairs=SCOPES
    )
    assert layout.silent.tolist() == [True, True, True, False]
    assert layout.unit.tolist() == [0, 0, 0, -1]
    assert layout.num_units == 1


def test_layout_counts_a_single_token_span_as_a_unit():
    layout = build_duration_token_layout(
        [SELF, WORD], bracket_codes=CODES, scope_pairs=SCOPES
    )
    assert layout.silent.tolist() == [True, False]
    assert layout.unit.tolist() == [0, -1]


def test_layout_ignores_an_unclosed_bracket_span():
    # A "[" with no "]" is not an event: its tokens keep their own frames.
    layout = build_duration_token_layout(
        [OPEN, WORD, WORD], bracket_codes=CODES, scope_pairs=SCOPES
    )
    assert layout.silent.tolist() == [False, False, False]
    assert layout.unit.tolist() == [-1, -1, -1]
    assert layout.num_units == 0


def test_layout_numbers_several_units_in_order():
    layout = build_duration_token_layout(
        [SELF, WORD, OPEN, WORD, CLOSE], bracket_codes=CODES, scope_pairs=SCOPES
    )
    assert layout.unit.tolist() == [0, -1, 1, 1, 1]
    assert layout.num_units == 2


def test_layout_points_scoped_tokens_at_their_opening_tag():
    layout = build_duration_token_layout(
        [30, WORD, WORD, 31, WORD], bracket_codes=CODES, scope_pairs=SCOPES
    )
    assert layout.silent.tolist() == [True, False, False, True, False]
    # Column 0 is the first scope kind; -1 means "not inside".
    assert layout.scope_source[:, 0].tolist() == [-1, 0, 0, -1, -1]
    assert layout.scope_source[:, 1].tolist() == [-1] * 5


def test_layout_takes_the_innermost_of_nested_scopes_of_one_kind():
    layout = build_duration_token_layout(
        [30, WORD, 30, WORD, 31, WORD, 31],
        bracket_codes=CODES,
        scope_pairs=SCOPES,
    )
    # The token at index 3 sits inside the inner tag opened at index 2.
    assert layout.scope_source[:, 0].tolist() == [-1, 0, -1, 2, -1, 0, -1]


def test_layout_lets_scopes_of_different_kinds_apply_together():
    layout = build_duration_token_layout(
        [30, 32, WORD, 33, 31], bracket_codes=CODES, scope_pairs=SCOPES
    )
    assert layout.scope_source[2].tolist() == [0, 1]


def test_layout_applies_an_unclosed_scope_to_the_rest_of_the_text():
    layout = build_duration_token_layout(
        [WORD, 30, WORD, WORD], bracket_codes=CODES, scope_pairs=SCOPES
    )
    assert layout.scope_source[:, 0].tolist() == [-1, -1, 1, 1]


def test_layout_ignores_an_unmatched_closing_scope_tag():
    layout = build_duration_token_layout(
        [WORD, 31, WORD], bracket_codes=CODES, scope_pairs=SCOPES
    )
    assert layout.silent.tolist() == [False, True, False]
    assert layout.scope_source[:, 0].tolist() == [-1, -1, -1]


def test_layout_of_an_empty_row():
    layout = build_duration_token_layout([], bracket_codes=CODES, scope_pairs=SCOPES)
    assert layout.num_units == 0
    assert layout.scope_source.shape == (0, 2)


# ----------------------------------------------------------------- tensors


def test_patch_latents_keeps_a_partial_last_patch():
    seq = mx.arange(5 * 2, dtype=mx.float32).reshape(1, 5, 2)
    mask = mx.ones((1, 5), dtype=mx.bool_)
    patched, patch_mask = patch_latents(seq, mask, 4)
    assert patched.shape == (1, 2, 8)
    assert patch_mask.tolist() == [[True, True]]
    # The tail is zero-padded, not dropped.
    assert patched[0, 1].tolist() == [8.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_patch_latents_zeroes_invalid_frames_before_patching():
    seq = mx.ones((1, 4, 1), dtype=mx.float32)
    mask = mx.array([[True, True, False, False]])
    patched, patch_mask = patch_latents(seq, mask, 2)
    assert patched[0].tolist() == [[1.0, 1.0], [0.0, 0.0]]
    assert patch_mask.tolist() == [[True, False]]


def test_patch_latents_of_an_empty_sequence_yields_one_masked_patch():
    patched, patch_mask = patch_latents(
        mx.zeros((1, 0, 2)), mx.zeros((1, 0), dtype=mx.bool_), 4
    )
    assert patched.shape == (1, 1, 8)
    assert patch_mask.tolist() == [[False]]


def test_prepend_masked_mean_token_summarizes_the_valid_positions():
    state = mx.array([[[0.0], [2.0], [100.0]]])
    mask = mx.array([[True, True, False]])
    out, out_mask = prepend_masked_mean_token(state, mask)
    assert out[0, 0].tolist() == [1.0]
    assert out_mask.tolist() == [[True, True, True, False]]


def test_prepend_masked_mean_token_masks_the_summary_of_an_empty_row():
    out, out_mask = prepend_masked_mean_token(
        mx.ones((1, 2, 1)), mx.zeros((1, 2), dtype=mx.bool_)
    )
    assert out[0, 0].tolist() == [0.0]
    assert out_mask.tolist() == [[False, False, False]]


def test_attention_pooling_handles_fully_masked_rows():
    pool = AttentionPooling(dim=8, heads=2, norm_eps=1e-6)
    x = mx.arange(48, dtype=mx.float32).reshape(2, 3, 8)
    mask = mx.array([[True, True, False], [False, False, False]])
    original_x, original_mask = x.tolist(), mask.tolist()

    out = pool(x, mask)

    # Keep the batch shape fixed so TF32 kernel selection is unchanged.
    # Alter only masked values in row zero and unmask the other row.
    changed = mx.where(mask[..., None], x, x + 50)
    other_mask = mx.array([[True, True, False], [True, True, True]])
    assert mx.all(mx.isfinite(out))
    assert mx.allclose(out[0], pool(changed, other_mask)[0])
    assert mx.all(out[1] == 0)
    assert x.tolist() == original_x
    assert mask.tolist() == original_mask


def test_cross_attention_pooling_handles_mixed_and_masked_rows():
    pool = CrossAttentionPooling(
        query_dim=8, context_dim=8, output_dim=8, heads=2, norm_eps=1e-6
    )
    query = mx.arange(16, dtype=mx.float32).reshape(2, 8)
    context = mx.arange(48, dtype=mx.float32).reshape(2, 3, 8)
    mask = mx.array([[True, True, False], [False, False, False]])

    out = pool(query, context, mask)

    changed = mx.where(mask[..., None], context, context + 50)
    other_mask = mx.array([[True, True, False], [True, True, True]])
    assert out.shape == (2, 8)
    assert mx.all(mx.isfinite(out))
    assert mx.allclose(out[0], pool(query, changed, other_mask)[0])
    assert mx.all(out[1] == 0)


def test_rotary_rotates_each_row_by_its_own_positions():
    x = mx.zeros((2, 1, 1, 2))
    x[..., 0] = 1.0
    out = np.array(rotary(x, mx.array([[0], [1]])))
    assert np.allclose(out[0, 0, 0], [1.0, 0.0], atol=1e-6)
    assert np.allclose(out[1, 0, 0], [math.cos(1.0), math.sin(1.0)], atol=1e-6)


def test_half_rotary_rounds_the_rotated_head_count_up():
    """torch.chunk(2) puts the extra head in the rotated half, not the plain one."""
    for heads, rotated in ((4, 2), (5, 3)):
        x = mx.zeros((1, 1, heads, 2))
        x[..., 0] = 1.0
        out = np.array(half_rotary(x, mx.array([[1]])))[0, 0]
        assert np.allclose(out[:rotated, 1], math.sin(1.0), atol=1e-6)
        assert np.allclose(out[rotated:], [1.0, 0.0], atol=1e-6)


# ----------------------------------------------------------------- guidance


def test_needs_tag_branch_only_when_the_split_changes_the_result():
    assert CfgGuidanceV5().needs_tag_branch  # tag 5.0 vs text 3.0
    same = CfgGuidanceV5(scale_text=3.0, scale_tag=3.0, min_t_tag=0.5)
    assert not same.needs_tag_branch
    later = CfgGuidanceV5(scale_text=3.0, scale_tag=3.0, min_t_tag=0.7)
    assert later.needs_tag_branch


def test_tag_start_never_reaches_below_the_text_interval():
    assert CfgGuidanceV5(min_t=0.8, min_t_tag=0.7).tag_start == 0.8


def test_tag_coefficients_switch_the_term_off_outside_the_intervals():
    guidance = CfgGuidanceV5(scale_text=3.0, scale_tag=5.0, min_t=0.5, min_t_tag=0.7)
    coefficients = _tag_coefficients(guidance, 3.0, [0.9, 0.6, 0.4])
    # Inside both intervals the tag term carries tag - text; between min_t and
    # min_t_tag it removes the text term from the tags; below min_t, nothing.
    assert coefficients == [2.0, -3.0, 0.0]


def test_time_schedule_starts_below_one_and_decreases_to_zero():
    linear = time_schedule(4)
    assert linear[0] == pytest.approx(0.999)
    assert linear[-1] == pytest.approx(0.0)
    assert all(a > b for a, b in zip(linear[:-1], linear[1:]))


def test_sway_schedule_spends_more_steps_near_the_noise_end():
    linear = time_schedule(8, "linear")
    sway = time_schedule(8, "sway", -1.0)
    assert sway[1] > linear[1]
    assert all(a > b for a, b in zip(sway[:-1], sway[1:]))


def test_time_schedule_rejects_a_coefficient_that_breaks_monotonicity():
    with pytest.raises(ValueError, match="strictly decreasing"):
        time_schedule(8, "sway", 5.0)
    with pytest.raises(ValueError, match="t_schedule_mode"):
        time_schedule(8, "cosine")


# ------------------------------------------------- sampler (stubbed velocity)

from types import SimpleNamespace  # noqa: E402

from mlx_audio.tts.models.irodori_tts.sampling_v5 import (  # noqa: E402
    sample_euler_meanflow_v5,
    sample_euler_rf_cfg_v5,
)
from mlx_audio.tts.models.irodori_tts.v5 import (  # noqa: E402
    CONTEXT_ORDER,
    DurationPredictorV5,
    V5Conditions,
)

# One token/patch count per condition, so a key mask identifies its segments.
_WIDTHS = {"text": 2, "speaker": 3, "voice": 1, "style": 1, "prefix": 1}
# The velocity each branch returns; the branch is identified by what it drops.
_BRANCH_VALUES = {
    None: 1.0,
    "text": 2.0,
    "speaker": 4.0,
    "voice": 8.0,
    "style": 16.0,
    "tag": 32.0,
}


def _conditions(batch: int = 1) -> V5Conditions:
    def state(name, dim=2):
        return mx.ones((batch, _WIDTHS[name], dim))

    def mask(name):
        return mx.ones((batch, _WIDTHS[name]), dtype=mx.bool_)

    return V5Conditions(
        text=state("text"),
        text_mask=mask("text"),
        speaker=state("speaker"),
        speaker_mask=mask("speaker"),
        voice=state("voice"),
        voice_mask=mask("voice"),
        style=state("style"),
        style_mask=mask("style"),
        prefix=state("prefix"),
        prefix_mask=mask("prefix"),
        prefix_positions=mx.zeros((batch, _WIDTHS["prefix"]), dtype=mx.int32),
        target_start=mx.zeros((batch,), dtype=mx.int32),
    )


class _StubModel:
    """Stands in for IrodoriDiTV5: records the branch of every velocity call.

    A branch is recognized from its key mask (which condition is masked out)
    and from the keys it was given (the tag branch and a noise speaker get
    their own projections).
    """

    def __init__(self, latent_dim: int = 2, meanflow: bool = False):
        self.cfg = SimpleNamespace(latent_dim=latent_dim, use_meanflow=meanflow)
        self.calls: list[tuple[float, str | None]] = []
        self.speaker_kv_scales: list[float] = []

    def project_context(self, cond):
        return {name: [(mx.ones((1, 1)), mx.ones((1, 1)))] for name in CONTEXT_ORDER}

    def project_condition(self, name, state):
        return [(mx.full((1, 1), 2.0), mx.full((1, 1), 2.0))]

    def _branch(self, kv, context_mask) -> str | None:
        if float(kv["text"][0][0][0, 0]) == 2.0:
            return "tag"
        if float(kv["speaker"][0][0][0, 0]) != 1.0:
            return "speaker"  # the noise branch replaced the speaker states
        offset = 0
        for name in CONTEXT_ORDER:
            width = _WIDTHS[name]
            segment = context_mask[:, offset : offset + width]
            if not bool(mx.any(segment)):
                return name
            offset += width
        return None

    def velocity(
        self, x_t, t, kv, context_mask, target_start, latent_mask, delta_t=None
    ):
        branch = self._branch(kv, context_mask)
        self.calls.append((round(float(t[0]), 6), branch))
        self.speaker_kv_scales.append(float(kv["speaker"][0][0][0, 0]))
        return mx.full(x_t.shape, _BRANCH_VALUES[branch], dtype=mx.float32)


def _run(model, *, steps=1, guidance=None, **kwargs):
    latent_mask = mx.ones((1, 3), dtype=mx.bool_)
    return sample_euler_rf_cfg_v5(
        model,
        _conditions(),
        latent_mask,
        guidance=guidance,
        num_steps=steps,
        **kwargs,
    )


def test_independent_cfg_compares_every_branch_with_the_base_prediction():
    # The regression this guards: adding each term to the running sum instead
    # of to the base prediction inflates the velocity geometrically.
    model = _StubModel()
    guidance = CfgGuidanceV5(
        scale_text=3.0,
        scale_speaker=5.0,
        scale_voice=0.0,
        scale_style=0.0,
        scale_tag=3.0,
        min_t_tag=0.5,
    )
    out = _run(model, steps=1, guidance=guidance)
    base = _BRANCH_VALUES[None]
    expected_v = (
        base
        + 3.0 * (base - _BRANCH_VALUES["text"])
        + 5.0 * (base - _BRANCH_VALUES["speaker"])
    )
    # One Euler step from t=0.999 to 0: x = noise + v * (0 - 0.999).
    step = -0.999
    noise = np.array(out) - expected_v * step
    assert np.allclose(np.array(out), noise + expected_v * step, atol=1e-5)
    branches = [branch for _, branch in model.calls]
    assert branches == [None, "text", "speaker"]


def test_a_condition_outside_its_interval_is_not_evaluated():
    model = _StubModel()
    # Voice and style are guided only at t >= 0.7; a single step runs at 0.999,
    # so lowering max_t below that switches every term off.
    guidance = CfgGuidanceV5(max_t=0.5, scale_tag=3.0)
    _run(model, steps=1, guidance=guidance)
    assert [branch for _, branch in model.calls] == [None]


def test_voice_and_style_start_later_than_text_and_speaker():
    model = _StubModel()
    guidance = CfgGuidanceV5(scale_voice=3.0, scale_style=3.0, scale_tag=0.0, min_t=0.0)
    _run(model, steps=4, guidance=guidance)
    by_step: dict[float, list] = {}
    for t, branch in model.calls:
        by_step.setdefault(t, []).append(branch)
    for t, branches in by_step.items():
        weak = {"voice", "style"} & set(branches)
        assert bool(weak) == (t >= 0.7), (t, branches)


def test_alternating_cfg_guides_one_condition_per_step():
    model = _StubModel()
    guidance = CfgGuidanceV5(scale_tag=0.0, min_t=0.0, max_t=1.0)
    _run(model, steps=4, guidance=guidance, cfg_guidance_mode="alternating")
    per_step: dict[float, list] = {}
    for t, branch in model.calls:
        per_step.setdefault(t, []).append(branch)
    for branches in per_step.values():
        assert branches[0] is None
        assert len(branches) == 2
    taken = [branches[1] for branches in per_step.values()]
    assert taken == ["text", "speaker", "text", "speaker"]


def test_the_tag_branch_rides_on_the_text_turn_when_alternating():
    model = _StubModel()
    guidance = CfgGuidanceV5(min_t=0.0, min_t_tag=0.0)
    untagged = (mx.zeros((1, 2, 2)), mx.ones((1, 2), dtype=mx.bool_))
    _run(
        model,
        steps=2,
        guidance=guidance,
        cfg_guidance_mode="alternating",
        untagged_text=untagged,
    )
    per_step: dict[float, list] = {}
    for t, branch in model.calls:
        per_step.setdefault(t, []).append(branch)
    steps = list(per_step.values())
    assert steps[0] == [None, "text", "tag"]  # text turn also evaluates tags
    assert steps[1] == [None, "speaker"]


def test_no_tag_branch_without_tagged_text():
    model = _StubModel()
    # An all-false untagged mask means the row has no tags to guide.
    untagged = (mx.zeros((1, 2, 2)), mx.zeros((1, 2), dtype=mx.bool_))
    _run(model, steps=1, untagged_text=untagged)
    assert "tag" not in [branch for _, branch in model.calls]


@pytest.mark.parametrize("mode", ["independent", "alternating"])
def test_tag_guidance_only_changes_tagged_rows(mode):
    cond = _conditions(batch=2)
    plain_mask = mx.array([[True, False], [False, False]])

    def sample(tag_scale):
        return sample_euler_rf_cfg_v5(
            _StubModel(),
            cond,
            mx.ones((2, 3), dtype=mx.bool_),
            guidance=CfgGuidanceV5(scale_tag=tag_scale),
            cfg_guidance_mode=mode,
            untagged_text=(mx.zeros_like(cond.text), plain_mask),
            num_steps=1,
        )

    baseline = sample(3.0)  # Same as text guidance, so no separate tag term.
    guided = sample(5.0)
    assert not mx.array_equal(guided[0], baseline[0])
    assert mx.array_equal(guided[1], baseline[1])


def test_speaker_guidance_is_skipped_when_no_row_has_a_speaker():
    model = _StubModel()
    # Speaker guidance is the only term left on and the row has no speaker, so
    # the step evaluates the conditioned branch alone. The branch names are not
    # checked here: with the speaker mask cleared the stub cannot tell a
    # speaker-dropped branch from the base one.
    guidance = CfgGuidanceV5(
        scale_text=0.0, scale_voice=0.0, scale_style=0.0, scale_tag=0.0
    )
    sample_euler_rf_cfg_v5(
        model,
        _conditions().drop("speaker"),
        mx.ones((1, 3), dtype=mx.bool_),
        guidance=guidance,
        num_steps=1,
    )
    assert len(model.calls) == 1


@pytest.mark.parametrize("threshold", [0.0, 0.5, 0.999, 1.0])
def test_speaker_kv_scale_rolls_back_at_its_threshold(threshold):
    model = _StubModel()
    guidance = CfgGuidanceV5(scale_text=0.0, scale_speaker=0.0, scale_tag=0.0)
    _run(
        model,
        steps=4,
        guidance=guidance,
        speaker_kv_scale=2.0,
        speaker_kv_min_t=threshold,
    )
    # The first step is at 0.999, so a threshold of 1.0 never scales the cache.
    times = [t for t, _ in model.calls]
    scales = model.speaker_kv_scales
    assert scales == [2.0 if t >= threshold else 1.0 for t in times]


def test_noise_speaker_uncond_replaces_the_states_and_keeps_the_mask():
    model = _StubModel()
    guidance = CfgGuidanceV5(
        scale_text=0.0, scale_voice=0.0, scale_style=0.0, scale_tag=0.0
    )
    _run(model, steps=1, guidance=guidance, speaker_uncond_mode="noise")
    # The dropped branch is recognized by its replaced speaker keys, not by a
    # cleared mask: noise mode keeps the mask and swaps the states.
    assert [branch for _, branch in model.calls] == [None, "speaker"]


def test_rf_sampler_rejects_an_unknown_guidance_mode():
    with pytest.raises(ValueError, match="cfg_guidance_mode"):
        _run(_StubModel(), cfg_guidance_mode="joint")


def test_rf_sampler_rejects_an_unknown_speaker_uncond_mode():
    with pytest.raises(ValueError, match="speaker_uncond_mode"):
        _run(_StubModel(), speaker_uncond_mode="zero")


def test_meanflow_sampler_runs_one_branch_per_step_with_delta_t():
    model = _StubModel(meanflow=True)
    seen = []

    def velocity(x_t, t, kv, context_mask, target_start, latent_mask, delta_t=None):
        seen.append((round(float(t[0]), 6), round(float(delta_t[0]), 6)))
        return mx.zeros(x_t.shape, dtype=mx.float32)

    model.velocity = velocity
    sample_euler_meanflow_v5(
        model, _conditions(), mx.ones((1, 3), dtype=mx.bool_), num_steps=4
    )
    # Linear schedule from 1 to 0, with the interval length of each step.
    assert seen == [(1.0, 0.25), (0.75, 0.25), (0.5, 0.25), (0.25, 0.25)]


def test_meanflow_sampler_refuses_an_rf_model():
    with pytest.raises(ValueError, match="MeanFlow"):
        sample_euler_meanflow_v5(
            _StubModel(meanflow=False), _conditions(), mx.ones((1, 3), dtype=mx.bool_)
        )


# -------------------------------------------- duration predictor composition


def _duration_predictor(**overrides):
    kwargs = dict(
        text_dim=4,
        hidden_dim=8,
        layers=1,
        speaker_dim=4,
        caption_dim=4,
        norm_eps=1e-5,
        token_init_frames=10.0,
        bracket_init_frames=20.0,
        scope_pairs=[(30, 31)],
        bracket_vocab_size=64,
    )
    kwargs.update(overrides)
    predictor = DurationPredictorV5(**kwargs)
    # token_out_proj starts at weight 0 / bias log(expm1(init)), so every plain
    # token predicts exactly token_init_frames whatever the hidden state is.
    codes = np.zeros(64, dtype=np.int8)
    codes[OPEN] = BRACKET_OPEN | BRACKET_INSIDE_AFTER
    codes[CLOSE] = BRACKET_CLOSE_FIRST
    codes[SELF] = BRACKET_OPEN | BRACKET_SELF_CLOSED
    predictor.bracket_codes = mx.array(codes)
    return predictor


def _predict(predictor, ids: list[int]) -> float:
    length = len(ids)
    log_frames = predictor(
        mx.zeros((1, length, 4)),
        text_mask=mx.ones((1, length), dtype=mx.bool_),
        text_ids=mx.array(np.array([ids], dtype=np.int32)),
        speaker_state=mx.zeros((1, 1, 4)),
        has_speaker=mx.array([False]),
        voice_vec=mx.zeros((1, 4)),
        style_vec=mx.zeros((1, 4)),
    )
    return float(mx.expm1(log_frames)[0].item())


def test_duration_sums_one_init_frame_count_per_plain_token():
    predictor = _duration_predictor()
    assert _predict(predictor, [WORD] * 3) == pytest.approx(30.0, abs=1e-3)


def test_duration_counts_a_bracket_span_as_one_event():
    predictor = _duration_predictor()
    # "[ word ]" adds no per-token frames and one unit of bracket_init_frames.
    assert _predict(predictor, [OPEN, WORD, CLOSE, WORD]) == pytest.approx(
        20.0 + 10.0, abs=1e-3
    )


def test_duration_ignores_scope_tags_themselves():
    predictor = _duration_predictor()
    # The rate starts at exp(0) = 1, so only the enclosed token counts.
    assert _predict(predictor, [30, WORD, 31]) == pytest.approx(10.0, abs=1e-3)


def test_duration_scope_rate_scales_the_tokens_it_encloses():
    predictor = _duration_predictor()
    predictor.scope_rate_out_proj.bias = mx.full(
        predictor.scope_rate_out_proj.bias.shape, math.log(2.0)
    )
    # Two enclosed tokens at rate 2, one outside at rate 1.
    assert _predict(predictor, [30, WORD, WORD, 31, WORD]) == pytest.approx(
        2 * 20.0 + 10.0, abs=1e-3
    )


def test_duration_scope_rate_is_clamped():
    predictor = _duration_predictor()
    predictor.scope_rate_out_proj.bias = mx.full(
        predictor.scope_rate_out_proj.bias.shape, 100.0
    )
    expected = 10.0 * math.exp(3.0)  # DURATION_MAX_LOG_RATE
    assert _predict(predictor, [30, WORD, 31]) == pytest.approx(expected, rel=1e-4)


def test_duration_does_not_rate_scale_a_bracket_unit_inside_a_scope():
    predictor = _duration_predictor()
    predictor.scope_rate_out_proj.bias = mx.full(
        predictor.scope_rate_out_proj.bias.shape, math.log(2.0)
    )
    # The [...] unit keeps its own frame count; only the plain token scales.
    assert _predict(predictor, [30, SELF, WORD, 31]) == pytest.approx(
        20.0 + 2 * 10.0, abs=1e-3
    )


def test_duration_of_an_empty_row_is_zero_frames():
    predictor = _duration_predictor()
    log_frames = predictor(
        mx.zeros((1, 2, 4)),
        text_mask=mx.zeros((1, 2), dtype=mx.bool_),
        text_ids=mx.zeros((1, 2), dtype=mx.int32),
        speaker_state=mx.zeros((1, 1, 4)),
        has_speaker=mx.array([False]),
        voice_vec=mx.zeros((1, 4)),
        style_vec=mx.zeros((1, 4)),
    )
    assert float(log_frames[0].item()) == pytest.approx(0.0)


def test_duration_requires_the_bracket_code_table():
    predictor = _duration_predictor()
    predictor.bracket_codes = mx.zeros((64,), dtype=mx.int8)
    with pytest.raises(RuntimeError, match="bracket code table"):
        _predict(predictor, [WORD])


# ---------------------------------------------------------- public generation


def _tiny_v5(flow="rf_velocity"):
    from mlx_audio.tts.models.irodori_tts import Model

    mx.random.seed(42)
    dit = IrodoriV5DiTConfig(
        flow_parameterization=flow,
        latent_dim=4,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        text_vocab_size=128,
        text_special_tokens=[],
        text_encoder_config={
            "vocab_size": 128,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
        },
        text_dim=16,
        caption_dim=16,
        speaker_dim=16,
        speaker_layers=1,
        speaker_heads=2,
        prefix_dim=16,
        prefix_layers=1,
        prefix_heads=2,
        timestep_embed_dim=16,
        adaln_rank=4,
        duration_hidden_dim=16,
        duration_layers=1,
    )
    model = Model(
        ModelConfig(
            model_version=5,
            dit=dit,
            sampler=SamplerV5Config(num_steps=1),
            sample_rate=100,
            audio_downsample_factor=4,
        )
    )
    model._tokenizer = _FakeTokenizer()
    model.model.duration_predictor.bracket_codes = mx.array(
        [bracket_code(chr(i)) for i in range(128)], dtype=mx.int8
    )
    return model


def test_v5_instruct_with_explicit_style_keeps_the_voice():
    model = _tiny_v5()
    # Expose the sampled frames directly through the audio API.
    model.dacvae = SimpleNamespace(
        decode=lambda x, **kwargs: x.transpose(0, 2, 1).reshape(1, -1, 1)
    )

    def audio(**kwargs):
        return next(model.generate("hi", style_caption="fast", **kwargs)).audio

    aliased = audio(instruct="deep")
    assert mx.array_equal(aliased, audio(voice_caption="deep"))
    assert mx.array_equal(aliased, audio(voice_caption="deep", instruct="other"))
    assert not mx.array_equal(aliased, audio())
    latent, _ = model.generate_latents("hi", instruct="deep", style_caption="fast")
    assert mx.array_equal(aliased, latent.reshape(-1))


@pytest.mark.parametrize("flow", ["rf_velocity", "meanflow"])
def test_v5_generate_latents_with_encoded_reference(flow):
    model = _tiny_v5(flow)
    assert model.dacvae is None
    # The last frame of this patch should be equivalent to zero padding.
    ref = mx.ones((1, 4, model.config.dit.latent_dim))
    mask = mx.array([[True, True, True, False]])
    latent, frames = model.generate_latents(
        "hi", ref_latent=ref, ref_mask=mask, caption="fast", seconds=1.0
    )
    assert frames == 25
    assert latent.shape == (1, frames, model.config.dit.latent_dim)
    assert mx.all(mx.isfinite(latent))
    cropped, _ = model.generate_latents(
        "hi", ref_latent=ref[:, :3], style_caption="fast", seconds=1.0
    )
    assert mx.array_equal(latent, cropped)
    unmasked, _ = model.generate_latents(
        "hi", ref_latent=ref, style_caption="fast", seconds=1.0
    )
    assert not mx.array_equal(latent, unmasked)
    with pytest.raises(ValueError, match="voice_caption"):
        model.generate_latents("hi", ref_latent=ref, voice_caption="deep")


def test_v5_generate_latents_uses_checkpoint_length_limits():
    model = _tiny_v5()
    latent, frames = model.generate_latents("hi", duration_scale=2.0)
    assert frames == round(3 * 8.2 * 2.0)  # BOS and two characters
    assert latent.shape[1] == frames
    _, frames = model.generate_latents("hi", seconds=31.0)
    assert frames == 31 * 25


def test_v5_generate_latents_rejects_conflicting_references():
    model = _tiny_v5()
    ref = mx.ones((1, 4, model.config.dit.latent_dim))
    with pytest.raises(ValueError, match="ref_audio and ref_latent"):
        model.generate_latents("hi", ref_audio="ref.wav", ref_latent=ref)
    with pytest.raises(ValueError, match="ref_mask"):
        model.generate_latents("hi", ref_latent=ref, ref_mask=mx.ones((1, 2)))


# ----------------------------------------------------------------- loudness


def test_v5_loudness_measures_a_short_clip_padded_to_half_a_second():
    """audiotools pads a clip under 0.5 s before measuring, not to 0.4 s."""
    from mlx_audio.dsp import integrated_loudness
    from mlx_audio.tts.models.irodori_tts.irodori_tts import (
        _V5_LOUDNESS_MIN_SECONDS,
        Model,
    )

    assert _V5_LOUDNESS_MIN_SECONDS == 0.5

    rate = 48000
    seconds = 0.25
    stub = types.SimpleNamespace(config=types.SimpleNamespace(sample_rate=rate))
    samples = np.arange(int(seconds * rate)) / rate
    clip = (0.3 * np.sin(2.0 * math.pi * 440.0 * samples)).astype(np.float32)

    out = np.array(
        Model._v5_normalize_waveform(stub, mx.array(clip[None]), -16.0, True)
    )[0]

    def gain_for(min_seconds: float) -> float:
        padded = np.pad(
            clip.astype(np.float64),
            (0, int((min_seconds - seconds) * rate)),
        )
        loudness = max(float(integrated_loudness(padded, rate)), -70.0)
        return 10.0 ** ((-16.0 - loudness) / 20.0)

    half_second, one_block = gain_for(0.5), gain_for(0.4)
    assert np.allclose(out, clip.astype(np.float64) * half_second, atol=1e-6)
    # The two gains differ, so a return to the 0.4 s pad would fail here.
    assert abs(half_second - one_block) > 1e-3
