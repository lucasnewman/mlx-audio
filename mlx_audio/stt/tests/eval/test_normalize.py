import pytest

from mlx_audio.stt.eval.normalize import normalize_for_wer
from mlx_audio.stt.eval.wer import compute_wer


def test_normalize_lowercases_and_strips_punctuation():
    assert normalize_for_wer("Hello, WORLD!") == "hello world"


def test_normalize_preserves_apostrophes_and_maps_curly_apostrophes():
    assert normalize_for_wer("You'll see That’s fine.") == "you'll see that's fine"


def test_normalize_collapses_whitespace():
    assert normalize_for_wer("  A\t  spaced\nsentence.  ") == "a spaced sentence"


@pytest.mark.parametrize(
    "stored, composed",
    [
        ("Na\u0303o e\u0301 possi\u0301vel.", "não é possível"),
        ("no\u0323\u0301mba\u0300", "n\u1ecd\u0301mbà"),
        # NFC spells this Bengali letter with two code points.
        ("\u09b9\u09df\u09c7\u099b\u09c7,", "\u09b9\u09af\u09bc\u09c7\u099b\u09c7"),
    ],
)
def test_normalize_for_wer_ignores_unicode_form(stored, composed):
    assert normalize_for_wer(stored) == composed
    assert normalize_for_wer(composed) == composed
    assert compute_wer(normalize_for_wer(composed), normalize_for_wer(stored)).wer == 0


def test_normalize_for_wer_composes_after_lowercasing():
    # Only the lowercase Greek iota can compose with both marks in Μαΐου.
    word = "Μαι\u0308\u0301ου"
    reference = normalize_for_wer(word)
    hypothesis = normalize_for_wer(word.upper())
    assert compute_wer(reference, hypothesis).wer == 0
    assert reference == hypothesis == "μαΐου"
