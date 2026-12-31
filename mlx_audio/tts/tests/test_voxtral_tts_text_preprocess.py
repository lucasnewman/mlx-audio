import pytest

from mlx_audio.tts.models.voxtral_tts.text_preprocess import (
    sanitize_tts_input_text_for_demo,
)


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        ("Hello world", "Hello world."),
        ("Hello world!", "Hello world!"),
        ("well - actually", "well \u2014 actually."),
        ("self-aware", "self-aware."),
        ("Hello\nworld", "Hello world."),
        ("Wait....", "Wait..."),
        (
            "Revenue was 1,234,567",
            "Revenue was one million two hundred thirty-four thousand five hundred and sixty-seven.",
        ),
        ("Price: $100", "Price: one hundred dollars."),
        ("Price: $100.50", "Price: one hundred dollars and fifty cents."),
        ("Price: ¥100.50", "Price: one hundred point five-zero yen."),
        ("The deal was worth $5 million", "The deal was worth five million dollars."),
        ("Revenue hit $1.2 billion", "Revenue hit one point two billion dollars."),
        ("The fund raised €1 billion", "The fund raised one billion euros."),
        ("Sales passed $3 Billion", "Sales passed three billion dollars."),
        (
            "For $5, Million Dollar Baby was a bargain.",
            "For five dollars, Million Dollar Baby was a bargain.",
        ),
        (
            "They raised $1,250.75 million, mostly in bonds.",
            "They raised one thousand two hundred fifty point seven-five million "
            "dollars, mostly in bonds.",
        ),
        ("Revenue hit $3.5M", "Revenue hit three point five million dollars."),
        (
            "Fees fell to $20k, then rose.",
            "Fees fell to twenty thousand dollars, then rose.",
        ),
        ("It has €1.2bn in debt.", "It has one point two billion euros in debt."),
        ("The market is worth $2T.", "The market is worth two trillion dollars."),
        ("A $50K salary", "A fifty thousand dollar salary."),
        (
            "The budget was $1M and admission was $2.50.",
            "The budget was one million dollars and admission was two fifty.",
        ),
        ("They signed a $5 million deal.", "They signed a five million dollar deal."),
        ("A €1 billion telescope", "A one billion euro telescope."),
        ("Their £2 million investment", "Their two million pound investment."),
        ("They spent £2 million a year.", "They spent two million pounds a year."),
        (
            "It was worth £2 million yesterday.",
            "It was worth two million pounds yesterday.",
        ),
        (
            "The budget was $1 million and admission was $2.50.",
            "The budget was one million dollars and admission was two fifty.",
        ),
        (
            "Funding was $5 million, admission was $2.50 and parking was €1.",
            "Funding was five million dollars, admission was two dollars and fifty "
            "cents and parking was one euro.",
        ),
        ("A $1000000000000000000 million deal", "A $1000000000000000000 million deal."),
        ("Price: $1000000000000000000", "Price: $1000000000000000000."),
        ("Launched in (2024)", "Launched in (2024)."),
        (
            "The route (N/A) is unavailable",
            "The route\u2014not available\u2014is unavailable.",
        ),
        ("### Title\n- item one\n- item two", "Title item one item two."),
        ("See [docs](https://example.com/docs).", "See docs."),
        ("See https://example.com/docs right now", "See link right now."),
        ("A ```python\nprint(1)\n``` B", "A Code example omitted. B."),
        ("<b>Hello</b> <br> world", "Hello world."),
        ("x -- y", "x \u2014 y."),
        ("x\u200by", "xy."),
    ],
)
def test_sanitize_tts_input_text_for_demo_cases(input_text: str, expected: str) -> None:
    assert sanitize_tts_input_text_for_demo(input_text) == expected


@pytest.mark.parametrize("input_text", ["x\u200cy", "x\u200dy"])
def test_sanitize_tts_input_text_for_demo_preserves_zwj_and_zwnj(
    input_text: str,
) -> None:
    assert sanitize_tts_input_text_for_demo(input_text) == f"{input_text}."


@pytest.mark.parametrize("input_text", ["\u200b\u200b", "\n\t  "])
def test_sanitize_tts_input_text_for_demo_rejects_empty_after_sanitization(
    input_text: str,
) -> None:
    with pytest.raises(ValueError, match="Speech input is empty after sanitization"):
        sanitize_tts_input_text_for_demo(input_text)


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        (
            "'Nothing taught by force remains in the mind.'",
            "Nothing taught by force remains in the mind.",
        ),
        ('"Hello world"', "Hello world."),
        ("‘Hello world!’", "Hello world!"),
        ("“Hello world?”", "Hello world?"),
        ("  'Hello world.'  ", "Hello world."),
        ("'I don't know.'", "I don't know."),
        ("‘I don’t know.’", "I don’t know."),
    ],
)
def test_sanitize_tts_input_text_for_demo_strips_decorative_outer_quotes(
    input_text: str, expected: str
) -> None:
    assert sanitize_tts_input_text_for_demo(input_text) == expected


def test_sanitize_tts_input_text_for_demo_outer_quotes_match_unquoted() -> None:
    sentence = "Nothing taught by force remains in the mind."
    assert sanitize_tts_input_text_for_demo(
        f"'{sentence}'"
    ) == sanitize_tts_input_text_for_demo(sentence)


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        ("'Hi,' she said, 'bye.'", "'Hi,' she said, 'bye.'."),
        ('"Hi," she said, "bye."', '"Hi," she said, "bye.".'),
        ("He said 'hi'", "He said 'hi'."),
        ("'tis the season", "'tis the season."),
        ("''", "''."),
    ],
)
def test_sanitize_tts_input_text_for_demo_keeps_non_wrapping_quotes(
    input_text: str, expected: str
) -> None:
    assert sanitize_tts_input_text_for_demo(input_text) == expected
