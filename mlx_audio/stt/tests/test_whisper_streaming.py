from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_audio.stt.models.whisper.streaming import StreamingDecoder


def _decoder(steps):
    """Supply (token, audio peak, stronger padding peak) for each decoding step."""
    steps = iter(steps)
    tokenizer = SimpleNamespace(
        eot=3,
        sot=4,
        no_timestamps=5,
        transcribe=6,
        translate=7,
        sot_prev=8,
        sot_lm=9,
        no_speech=None,
        non_speech_tokens=(),
        sot_sequence=(4,),
        sot_sequence_including_notimestamps=(4, 5),
        encode=lambda text: [0],
        decode=lambda tokens: "".join(map(str, tokens)),
    )

    def decode(tokens, features, kv_cache):
        token, peak, padding = next(steps, (tokenizer.eot, 0, None))
        logits = mx.zeros((1, 1, 10))
        logits[0, 0, token] = 1
        qk = mx.zeros((1, 1, 1, features.shape[1]))
        qk[0, 0, 0, peak] = 1
        if padding is not None:
            qk[0, 0, 0, padding] = 2
        return logits, None, [qk]

    model = SimpleNamespace(
        dims=SimpleNamespace(n_text_ctx=16, n_vocab=10),
        dtype=mx.float32,
        alignment_heads=mx.array([[0, 0]]),
        get_tokenizer=lambda **kwargs: tokenizer,
        encoder=lambda mel: mel[:, ::2],
        decoder=decode,
    )
    return StreamingDecoder(model)


@pytest.mark.parametrize("padding", [(None, None), (None, 150), (1499, 1499)])
def test_final_timestamps_ignore_padding(padding):
    decoder = _decoder([(1, 10, padding[0]), (2, 20, padding[1])])
    result = decoder.decode_chunk(mx.zeros((300, 80)), is_last=True)

    assert result.tokens == [1, 2]
    assert (result.start_time, result.end_time) == (0.2, 0.42)


def test_padding_defers_partial_token_until_final_chunk():
    decoder = _decoder([(1, 10, 1499), (1, 120, 151), (2, 150, 151)])
    partial = decoder.decode_chunk(mx.zeros((200, 80)))
    assert partial.tokens == []

    # The last encoder frame covers just the 301st mel frame.
    final = decoder.decode_chunk(mx.zeros((101, 80)), is_last=True)
    assert final.tokens == [1, 2]
    assert (final.start_time, final.end_time) == (2.4, 3.01)
    assert decoder._emitted_frames == [120, 150]


@pytest.mark.parametrize("length", [0, 1])
def test_final_chunk_shorter_than_encoder_stride(length):
    decoder = _decoder([(1, 0, 1499)])
    result = decoder.decode_chunk(mx.zeros((length, 80)), is_last=True)

    assert (result.start_time, result.end_time) == (0.0, length / 100)
    assert decoder._emitted_frames == [0]
