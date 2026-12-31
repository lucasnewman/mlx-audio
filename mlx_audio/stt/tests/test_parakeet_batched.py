"""Batched Parakeet TDT decoding: a padded batch decodes each clip as it would
on its own."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_audio.stt.models.parakeet.parakeet import ParakeetTDT, ParakeetTDTArgs
from mlx_audio.stt.models.parakeet.rnnt import LSTM
from mlx_audio.utils import from_dict

FEATURES = 16
CONFIG = {
    "preprocessor": dict(
        sample_rate=16000,
        normalize="per_feature",
        window_size=0.025,
        window_stride=0.01,
        window="hann",
        features=FEATURES,
        n_fft=512,
        dither=0,
    ),
    "encoder": dict(
        feat_in=FEATURES,
        n_layers=2,
        d_model=32,
        n_heads=4,
        ff_expansion_factor=2,
        # 8x, as in Parakeet: three strided convolutions with pointwise ones
        # in between, so padded frames could reach valid ones.
        subsampling_factor=8,
        self_attention_model="rel_pos",
        subsampling="dw_striding",
        conv_kernel_size=5,
        subsampling_conv_channels=8,
        pos_emb_max_len=512,
    ),
    "decoder": dict(
        blank_as_pad=True,
        vocab_size=8,
        prednet=dict(pred_hidden=16, pred_rnn_layers=2),
    ),
    "joint": dict(
        num_classes=8,
        vocabulary=[f"▁w{i}" for i in range(8)],
        num_extra_outputs=4,
        jointnet=dict(
            joint_hidden=16, activation="relu", encoder_hidden=32, pred_hidden=16
        ),
    ),
    "decoding": dict(
        model_type="tdt", durations=[0, 1, 2, 3], greedy=dict(max_symbols=3)
    ),
}
CLIP_FRAMES = (93, 160, 121, 41)


@pytest.fixture(autouse=True)
def on_cpu():
    # Compare batched and single-clip results on the CPU: Metal's float32
    # matmul rounds differently for one row than for several, which these
    # tests would mistake for padding leaks.
    with mx.stream(mx.cpu):
        yield


@pytest.fixture
def model():
    mx.random.seed(3)
    model = ParakeetTDT(from_dict(ParakeetTDTArgs, CONFIG))
    # mlx initialises conv biases to zero, which would hide padding leaks.
    for layer in model.encoder.pre_encode.conv:
        if isinstance(layer, nn.Conv2d):
            layer.bias = mx.random.normal(layer.bias.shape)
    model.eval()
    return model


@pytest.fixture
def clips():
    mx.random.seed(4)
    return [mx.random.normal((n, FEATURES)) for n in CLIP_FRAMES]


def pad_with_noise(clips):
    """Stack clips, filling the padding with noise: it must be ignored."""
    longest = max(c.shape[0] for c in clips)
    rows = [
        mx.concatenate([c, mx.random.normal((longest - c.shape[0], FEATURES))])
        for c in clips
    ]
    lengths = mx.array([c.shape[0] for c in clips], dtype=mx.int32)
    return mx.stack(rows), lengths


def tokens_of(result):
    return [(t.id, t.start, t.duration) for s in result.sentences for t in s.tokens]


def test_lstm_steps_each_clip_independently():
    mx.random.seed(0)
    lstm = LSTM(4, 3, num_layers=2)
    x = mx.random.normal((3, 1, 4))
    h0, c0 = mx.random.normal((2, 3, 3)), mx.random.normal((2, 3, 3))
    out, (h, c) = lstm(x, (h0, c0))
    assert out.shape == (3, 1, 3) and h.shape == (2, 3, 3)
    for b in range(3):
        out_b, (h_b, c_b) = lstm(x[b : b + 1], (h0[:, b : b + 1], c0[:, b : b + 1]))
        assert mx.allclose(out[b], out_b[0], atol=1e-4)
        assert mx.allclose(h[:, b], h_b[:, 0], atol=1e-4)
        assert mx.allclose(c[:, b], c_b[:, 0], atol=1e-4)


def test_lstm_sequence_matches_stepping():
    mx.random.seed(1)
    lstm = LSTM(4, 3, num_layers=2)
    seq = mx.random.normal((2, 5, 4))
    out, (h, _) = lstm(seq)
    state, steps = None, []
    for t in range(seq.shape[1]):
        step_out, state = lstm(seq[:, t : t + 1], state)
        steps.append(step_out)
    assert mx.allclose(out, mx.concatenate(steps, axis=1), atol=1e-5)
    assert mx.allclose(h, state[0], atol=1e-5)


def test_masked_batch_encodes_each_clip_as_alone(model, clips):
    padded, lengths = pad_with_noise(clips)
    batched, batched_lengths = model.encoder(padded, lengths, mask_padding=True)
    for b, clip in enumerate(clips):
        alone, alone_lengths = model.encoder(clip[None])
        n = alone_lengths.item()
        assert batched_lengths[b].item() == n
        assert mx.allclose(batched[b, :n], alone[0], atol=1e-4)


def encoder_features():
    """Varied random encoder output, so the decoder emits many different
    tokens and durations. Frames past a clip's length act as padding."""
    mx.random.seed(5)
    lengths = [23, 40, 31, 9]
    features = 3 * mx.random.normal((len(lengths), max(lengths), 32))
    return features, lengths


def test_batched_greedy_decode_matches_each_clip_alone(model):
    features, lengths = encoder_features()
    alone = [
        tokens_of(model._greedy_decode(features[b : b + 1, :n], mx.array([n]))[0])
        for b, n in enumerate(lengths)
    ]
    assert len({token[0] for clip in alone for token in clip}) > 3
    assert len({token[2] for clip in alone for token in clip}) > 2
    batched = model._greedy_decode(features, mx.array(lengths))
    assert [tokens_of(r) for r in batched] == alone


def test_batched_decode_matches_each_clip_alone(model, clips):
    alone = [tokens_of(model.decode(clip[None])[0]) for clip in clips]
    assert any(alone), "the random model should emit some tokens"
    padded, lengths = pad_with_noise(clips)
    batched = [tokens_of(r) for r in model.decode(padded, lengths=lengths)]
    assert batched == alone


@pytest.mark.parametrize("steps_per_sync", [1, 3, 64])
def test_steps_per_sync_does_not_change_results(model, steps_per_sync):
    features, lengths = encoder_features()
    expected = [tokens_of(r) for r in model._greedy_decode(features, mx.array(lengths))]
    model.decode_steps_per_sync = steps_per_sync
    results = model._greedy_decode(features, mx.array(lengths))
    assert [tokens_of(r) for r in results] == expected


@pytest.mark.parametrize("steps_per_sync", [0, -1])
def test_rejects_nonpositive_steps_per_sync(model, steps_per_sync, monkeypatch):
    # Fail fast if the loop tries to queue an empty block indefinitely.
    def unexpected_sync(*args):
        pytest.fail("queued a block without taking a decoding step")

    monkeypatch.setattr(mx, "async_eval", unexpected_sync)
    model.decode_steps_per_sync = steps_per_sync
    features, lengths = encoder_features()
    with pytest.raises(ValueError, match="decode_steps_per_sync"):
        model._greedy_decode(features, mx.array(lengths))


def test_empty_batch_rows_decode_to_nothing(model, clips):
    padded, _ = pad_with_noise(clips[:2])
    results = model.decode(padded, lengths=mx.array([0, 0], dtype=mx.int32))
    assert [r.text for r in results] == ["", ""]
