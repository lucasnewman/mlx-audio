"""Chatterbox Turbo streaming, checked with a scripted T3 sampler and S3Gen.

The real ``T3.inference_turbo_stream`` runs with its transformer and sampler
stubbed, so the chunking and end-of-stream logic is exercised without weights.
"""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_audio.tts.models.chatterbox_turbo.chatterbox_turbo import ChatterboxTurboTTS
from mlx_audio.tts.models.chatterbox_turbo.models.s3gen import S3GEN_SIL
from mlx_audio.tts.models.chatterbox_turbo.models.t3 import T3, T3Config

HP = T3Config.turbo()
EOS = HP.stop_speech_token
LOOKAHEAD_TOKENS = 3
SAMPLES_PER_TOKEN = 2
CHUNK_SIZE = 10
STREAMING_INTERVAL = CHUNK_SIZE / 25


class ScriptedT3:
    hp = HP
    _generate_speech_tokens = T3._generate_speech_tokens

    def __init__(self, *scripts):
        self.scripts = iter(scripts)
        self.calls = []

    def inference_turbo_stream(self, **kwargs):
        self.calls.append(kwargs)
        self.tokens = iter(next(self.scripts))
        yield from T3.inference_turbo_stream(self, **kwargs)

    def inference_turbo(self, **kwargs):
        self.tokens = iter(next(self.scripts))
        return T3.inference_turbo(self, **kwargs)

    def prepare_input_embeds(self, **kwargs):
        return mx.zeros((1, 1, 1)), 0

    def tfmr(self, inputs_embeds, cache):
        return mx.zeros((1, 1, 1)), cache

    def speech_head(self, hidden_states):
        return hidden_states

    def speech_emb(self, tokens):
        return mx.zeros((1, 1, 1))

    def _sample_token(self, *args, **kwargs):
        return mx.array([[next(self.tokens)]], dtype=mx.int32)


class ScriptedS3Gen:
    """Renders each token as samples; unfinalized passes hold back the lookahead."""

    def __init__(self):
        self.finalize = []

    def render(self, speech_tokens, finalize):
        self.finalize.append(finalize)
        tokens = speech_tokens[0]
        if not finalize:
            tokens = tokens[: max(tokens.shape[0] - LOOKAHEAD_TOKENS, 0)]
        return mx.repeat(tokens.astype(mx.float32), SAMPLES_PER_TOKEN)[None]

    def inference(self, speech_tokens, ref_dict, n_cfm_timesteps):
        return self.render(speech_tokens, True), None

    def inference_stream(
        self, speech_tokens, ref_dict, n_cfm_timesteps, prev_audio_samples, is_final
    ):
        audio = self.render(speech_tokens, is_final)
        return audio[:, prev_audio_samples:], audio.shape[1]


def build(*scripts):
    t3 = ScriptedT3(*scripts)
    s3gen = ScriptedS3Gen()
    model = ChatterboxTurboTTS(t3, s3gen=s3gen, ve=object(), s3tokenizer=object())
    model.tokenizer = lambda text, **kwargs: SimpleNamespace(
        input_ids=np.array([[1, 2, 3]])
    )
    model._conds = SimpleNamespace(t3=None, gen={})
    return model, t3, s3gen


def stream(model, text="Hello.", **kwargs):
    return list(
        model.generate(
            text, stream=True, streaming_interval=STREAMING_INTERVAL, **kwargs
        )
    )


def expected_audio(*speech):
    tokens = [t for tokens in speech for t in [*tokens, *[S3GEN_SIL] * 5]]
    return np.repeat(np.array(tokens, dtype=np.float32), SAMPLES_PER_TOKEN)


def joined_audio(results):
    return np.concatenate([np.array(r.audio) for r in results])


def test_eos_right_after_a_flushed_chunk_still_finalizes():
    speech = list(range(1, CHUNK_SIZE + 1))
    model, _, s3gen = build([*speech, EOS])

    results = stream(model)

    assert s3gen.finalize == [False, True]
    np.testing.assert_array_equal(joined_audio(results), expected_audio(speech))


def test_max_gen_len_right_after_a_flushed_chunk_still_finalizes():
    speech = list(range(1, 2 * CHUNK_SIZE + 1))
    model, t3, s3gen = build(speech)

    results = stream(model, max_tokens=len(speech))

    assert t3.calls[0]["max_gen_len"] == len(speech)
    assert s3gen.finalize == [False, False, True]
    np.testing.assert_array_equal(joined_audio(results), expected_audio(speech))


@pytest.mark.parametrize(
    "limit, script, expected",
    [
        (0, [], []),
        (1, [1], [1]),
        (3, [1, 2, 3], [1, 2, 3]),
        (3, [EOS], []),
        (3, [1, EOS], [1]),
    ],
)
@pytest.mark.parametrize("streaming", [True, False])
def test_first_prediction_counts_toward_limit_and_can_stop_generation(
    limit, script, expected, streaming
):
    # The sentinel must remain unsampled after the limit or EOS.
    t3 = ScriptedT3([*script, 99])
    kwargs = dict(t3_cond=None, text_tokens=mx.array([[1, 2]]), max_gen_len=limit)
    if streaming:
        chunks = list(t3.inference_turbo_stream(chunk_size=1, **kwargs))
        assert [final for _, final in chunks] == [False] * len(expected) + [True]
        tokens = mx.concatenate([chunk for chunk, _ in chunks], axis=1)
    else:
        tokens = t3.inference_turbo(**kwargs)

    assert tokens.tolist() == [expected]
    assert list(t3.tokens) == [99]


def test_immediate_eos_finishes_without_synthesizing_silence():
    model, _, s3gen = build([EOS, 2, EOS], [EOS, 2, EOS])
    results = stream(model)
    assert [(r.samples, r.is_final_chunk) for r in results] == [(0, True)]
    assert list(model.generate("Hello.")) == []
    assert s3gen.finalize == []


def test_caller_max_tokens_is_forwarded_as_max_gen_len():
    model, t3, _ = build([1, 2, EOS])

    stream(model, max_tokens=123)

    assert [call["max_gen_len"] for call in t3.calls] == [123]


def test_only_the_last_chunk_of_the_last_sentence_is_final():
    first = list(range(1, CHUNK_SIZE + 6))
    second = list(range(100, CHUNK_SIZE + 104))
    model, t3, _ = build([*first, EOS], [*second, EOS])

    results = stream(model, "One one. Two two.", max_tokens=16)

    assert len(t3.calls) == 2
    assert len(results) == 4
    assert all(r.is_streaming_chunk for r in results)
    assert [r.is_final_chunk for r in results] == [False, False, False, True]
    np.testing.assert_array_equal(joined_audio(results), expected_audio(first, second))
