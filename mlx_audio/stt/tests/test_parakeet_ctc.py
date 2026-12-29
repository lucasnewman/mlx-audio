import mlx.core as mx
import pytest

from mlx_audio.stt.models.parakeet.parakeet import Model, ParakeetCTC

VOCAB = ["▁no", "▁very", "▁good", "▁he", "l", "o"]
BLANK = len(VOCAB)
CONFIG = {
    "target": "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE",
    "preprocessor": {
        "sample_rate": 16000,
        "normalize": "per_feature",
        "window_size": 0.025,
        "window_stride": 0.01,
        "window": "hann",
        "features": 80,
        "n_fft": 512,
        "dither": 0.0,
    },
    "encoder": {
        "feat_in": 80,
        "n_layers": 1,
        "d_model": 32,
        "n_heads": 4,
        "ff_expansion_factor": 2,
        "subsampling_factor": 8,
        "self_attention_model": "rel_pos",
        "subsampling": "dw_striding",
        "conv_kernel_size": 9,
        "subsampling_conv_channels": 16,
        "pos_emb_max_len": 500,
    },
    "decoder": {"feat_in": 32, "num_classes": len(VOCAB), "vocabulary": VOCAB},
    "decoding": {"greedy": None},
}


def decode(frames):
    """Decode scripted frame labels (``_`` is the blank), 0.08 s per frame."""
    ids = [BLANK if frame == "_" else VOCAB.index(frame) for frame in frames.split()]
    model = Model.from_config(CONFIG)
    assert isinstance(model, ParakeetCTC)
    model.encoder = lambda mel: (mel, mx.array([len(ids)]))
    model.decoder = lambda features: mx.eye(BLANK + 1)[mx.array(ids)][None]
    return model.decode(mx.zeros((1, 1, 80)))[0]


@pytest.mark.parametrize(
    ("frames", "text"),
    [
        ("▁very ▁very _ ▁good", "very good"),
        ("▁no _ _ ▁no _ ▁no _", "no no no"),
        ("▁he l _ l o", "hello"),
    ],
    ids=["held", "words", "letters"],
)
def test_ctc_merges_repeats_only_without_a_blank_between(frames, text):
    assert decode(frames).text.strip() == text


def test_ctc_times_each_repeated_token():
    tokens = [t for s in decode("▁no _ ▁no ▁no").sentences for t in s.tokens]

    assert [round(t.start, 2) for t in tokens] == [0.0, 0.16]
    assert [round(t.end, 2) for t in tokens] == [0.16, 0.32]


def test_ctc_excludes_trailing_blanks_after_single_frame_repeat():
    result = decode("▁no _ ▁no _ _ _")

    assert result.text == "no no"
    assert result.sentences[0].tokens[-1].end == pytest.approx(0.24)
