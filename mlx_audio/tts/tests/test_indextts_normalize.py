"""Tests for the IndexTTS text normalizer character map.

The module is imported by file path so these tests do not pull in the heavy
``mlx_audio.tts.models.indextts`` package ``__init__`` (which imports model
weights / sentencepiece).
"""

import importlib.util
from pathlib import Path

import pytest

_NORMALIZE_PATH = (
    Path(__file__).resolve().parents[2] / "tts" / "models" / "indextts" / "normalize.py"
)
_spec = importlib.util.spec_from_file_location(
    "indextts_normalize_under_test", _NORMALIZE_PATH
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

CHAR_MAP = _mod.CHAR_MAP
normalize = _mod.normalize


def test_curly_double_quotes_are_mapped_to_apostrophe():
    # U+201C / U+201D must fold to a straight apostrophe like every other
    # quote/bracket variant in CHAR_MAP. They were previously absent because
    # the source line `""": "'", """: "'",` parsed as a triple-quoted string
    # literal, creating one bogus 7-char key and zero curly-quote entries.
    assert CHAR_MAP.get("“") == "'"
    assert CHAR_MAP.get("”") == "'"


def test_no_spurious_multichar_quote_key():
    # The accidental triple-quote produced a bogus key `: "'", ` (7 chars) that
    # could swallow unrelated text. The longest legitimate keys are the 3-char
    # dot/comma runs, so no key longer than that should exist.
    long_keys = {k for k in CHAR_MAP if len(k) > 3}
    assert long_keys == set()
    # And the specific bogus key must be gone.
    assert ': "\'", ' not in CHAR_MAP


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("She said “best” option", "She said 'best' option"),
        ("“quoted”", "'quoted'"),
    ],
)
def test_normalize_folds_curly_quotes(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It costs $2.50 today.", "It costs two dollars fifty cents today."),
        (
            "Pay $1,299.99 now.",
            "Pay one thousand two hundred ninety nine dollars ninety nine cents now.",
        ),
        ("It costs $0.99 each.", "It costs ninety nine cents each."),
        ("It costs $.25 each.", "It costs twenty five cents each."),
        ("Only $1 left.", "Only one dollar left."),
        ("It costs $5.", "It costs five dollars."),
        ("I have $5 10 apples.", "I have five dollars ten apples."),
    ],
)
def test_dollar_amounts_read_cents_separately(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Prices: $5,$10,$20.",
            "Prices, five dollars,ten dollars,twenty dollars.",
        ),
        ("Pay $5,then leave.", "Pay five dollars,then leave."),
        ("Pay $5, or $10.", "Pay five dollars, or ten dollars."),
        (
            "Prices: $1,000,$2,500.25.",
            "Prices, one thousand dollars,"
            "two thousand five hundred dollars twenty five cents.",
        ),
    ],
)
def test_dollar_amounts_preserve_following_commas(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Value 1000000000000000.", "Value one quadrillion."),
        (
            "Value 999999999999999999999.",
            "Value nine hundred ninety nine quintillion "
            "nine hundred ninety nine quadrillion "
            "nine hundred ninety nine trillion "
            "nine hundred ninety nine billion "
            "nine hundred ninety nine million "
            "nine hundred ninety nine thousand "
            "nine hundred ninety nine.",
        ),
        (
            "Value 1000000000000000000000.",
            "Value one zero zero zero zero zero zero zero zero zero zero "
            "zero zero zero zero zero zero zero zero zero zero zero.",
        ),
        (
            "I have 1000000000000000000000 coins and 7 apples.",
            "I have one zero zero zero zero zero zero zero zero zero zero "
            "zero zero zero zero zero zero zero zero zero zero zero coins "
            "and seven apples.",
        ),
    ],
)
def test_large_integers_are_read_without_stopping_normalization(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The rate is 3.5 percent.", "The rate is three point five percent."),
        ("It weighs 0.25 kg.", "It weighs zero point two five kg."),
        ("The probability is .25.", "The probability is zero point two five."),
        (".05 is small.", "zero point zero five is small."),
        ("Plot (1,2.5).", "Plot 'one,two point five'."),
        ("Plot (1,2,.5).", "Plot 'one,two,zero point five'."),
        ("Plot (1,2000.5).", "Plot 'one,two thousand point five'."),
        ("He scored 98.6, then left.", "He scored ninety eight point six, then left."),
        ("Version 2.0.", "Version two point zero."),
        (
            "About 1,234.5 units",
            "About one thousand two hundred thirty four point five units",
        ),
        ("About 1,000,000.5 units", "About one million point five units"),
        ("I have 3. Then 4.", "I have three. Then four."),
    ],
)
def test_decimal_numbers_are_read_with_point(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Version 1.2.3.", "Version one.two.three."),
        ("IP 10.0.0.1.", "IP ten.zero.zero.one."),
        ("Date 12.05.2024.", "Date twelve.five.two thousand twenty four."),
    ],
)
def test_dotted_runs_keep_their_integer_readings(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It costs $1.5 billion.", "It costs one point five billion dollars."),
        ("A $1.25 million grant", "A one point two five million dollars grant"),
        ("Only $1.05 billion", "Only one point zero five billion dollars"),
        ("They raised $2 million.", "They raised two million dollars."),
        ("About $.5 million", "About zero point five million dollars"),
        ("$1,500 thousand", "one thousand five hundred thousand dollars"),
        ("A $2.5M budget", "A two point five million dollars budget"),
        ("Sales hit $4bn.", "Sales hit four billion dollars."),
        ("Save $5K now", "Save five thousand dollars now"),
        ("a $3 million-dollar home", "a three million-dollar home"),
        ("$2 million dollars", "two million dollars"),
        ("Pay $5 more.", "Pay five dollars more."),
    ],
)
def test_scaled_dollar_amounts_keep_the_scale(text, expected):
    assert normalize(text) == expected
