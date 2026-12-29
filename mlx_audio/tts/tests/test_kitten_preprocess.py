import pytest

from mlx_audio.tts.models.kitten_tts.preprocess import (
    TextPreprocessor,
    expand_fractions,
    expand_ordinals,
    expand_time,
    expand_units,
)


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        # A bare time (no am/pm) followed by a word must keep the separating
        # space; the trailing whitespace used to be swallowed by the regex.
        ("3:30 tomorrow", "three thirty tomorrow"),
        ("9:05 and later", "nine oh five and later"),
        ("14:00 sharp", "fourteen hundred sharp"),
        ("meet at 3:30 then", "meet at three thirty then"),
        # A bare time followed by another number must not glue onto it.
        ("3:30 7", "three thirty 7"),
        # am/pm handling is unchanged: the space before the suffix is kept and
        # a following word stays separated.
        ("3:30pm", "three thirty pm"),
        ("3:30 pm tomorrow", "three thirty pm tomorrow"),
        ("9:05 AM", "nine oh five am"),
        ("12:00pm", "twelve pm"),
        ("14:00", "fourteen hundred"),
        ("3:30", "three thirty"),
    ],
)
def test_expand_time_keeps_trailing_space(input_text, expected):
    assert expand_time(input_text) == expected


def test_time_does_not_glue_onto_following_decimal_in_pipeline():
    # Regression: "3:30 0.5" used to become "three thirty0 five" because the
    # time ate the space and the glued "0.5" no longer parsed as a number.
    pp = TextPreprocessor(remove_punctuation=False, lowercase=False)
    assert pp("Meet me at 3:30 tomorrow.") == "Meet me at three thirty tomorrow."
    assert pp("The value is 3:30 0.5 here") == (
        "The value is three thirty zero point five here"
    )


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        # Every integer group is preserved through and beyond the named scales.
        ("1000000000000000", "one quadrillion"),
        (
            "1234000000000000",
            "one quadrillion two hundred thirty four trillion",
        ),
        ("1000000000000000000", "one quintillion"),
        ("1000000000000000007", "one quintillion seven"),
        ("1000000000000000.5", "one quadrillion point five"),
        (
            "999999999999999999999",
            "nine hundred ninety nine quintillion nine hundred ninety nine quadrillion "
            "nine hundred ninety nine trillion nine hundred ninety nine billion "
            "nine hundred ninety nine million nine hundred ninety nine thousand "
            "nine hundred ninety nine",
        ),
        (
            "1000000000000000000005",
            "one zero zero zero zero zero zero zero zero zero zero zero zero zero zero "
            "zero zero zero zero zero zero five",
        ),
        (
            "-1000000000000000000000",
            "negative one zero zero zero zero zero zero zero zero zero zero zero zero "
            "zero zero zero zero zero zero zero zero zero",
        ),
    ],
)
def test_pipeline_preserves_all_integer_groups(input_text, expected):
    assert TextPreprocessor()(input_text) == expected


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        ("1000000000000000007.50", "one quintillion seven"),
        ("-1,000,000,000,000,000,007.99", "negative one quintillion seven"),
        ("-0.75", "zero"),
    ],
)
def test_pipeline_truncates_decimals_exactly(input_text, expected):
    assert TextPreprocessor(replace_floats=False)(input_text) == expected


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        # Tens-multiple ordinals end in "-ieth", not "-yth": the general rule
        # used to append "th" to any word, turning "twenty" into "twentyth".
        ("the 20th century", "the twentieth century"),
        ("his 30th birthday", "his thirtieth birthday"),
        ("Happy 40th", "Happy fortieth"),
        ("the 50th anniversary", "the fiftieth anniversary"),
        ("the 90th percentile", "the ninetieth percentile"),
        ("the 120th customer", "the one hundred twentieth customer"),
        # Compound ordinals whose last word is not a tens multiple are unchanged.
        ("the 21st floor", "the twenty-first floor"),
        ("the 42nd marathon", "the forty-second marathon"),
        ("the 100th day", "the one hundredth day"),
    ],
)
def test_tens_ordinals_use_ieth(input_text, expected):
    assert expand_ordinals(input_text) == expected


def test_fraction_denominator_tens_use_ieth():
    # The denominator is verbalized with the same ordinal rule.
    assert expand_fractions("1/20 of the pie") == "one twentieth of the pie"
    assert expand_fractions("3/50 chance") == "three fiftieths chance"


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        ("-5°C", "negative five degrees Celsius"),
        ("It is -40°F today", "It is negative forty degrees Fahrenheit today"),
        ("a -2.5kg change", "a negative two point five kilograms change"),
        # A hyphen after a digit or a word is a range or a compound, not a sign.
        ("5-10kg", "5-ten kilograms"),
        ("sub-5ms", "sub-five milliseconds"),
        ("25°C", "twenty-five degrees Celsius"),
    ],
)
def test_expand_units_reads_a_leading_minus_sign(input_text, expected):
    assert expand_units(input_text) == expected


def test_negative_temperature_keeps_its_sign_in_pipeline():
    assert TextPreprocessor()("It is -5°C outside.") == (
        "it is negative five degrees celsius outside"
    )


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        # Only the digits next to the unit used to be converted, so "1,200 km"
        # became "1,two hundred kilometers" and then "onetwo hundred kilometers".
        ("The trail is 1,200 km long.", "the trail is twelve hundred kilometers long"),
        ("12,500kg", "twelve thousand five hundred kilograms"),
        (
            "-1,250.5 km",
            "negative one thousand two hundred fifty point five kilometers",
        ),
        ("1,00,000 km", "one hundred thousand kilometers"),
        ("our 1,000th customer", "our one thousandth customer"),
        ("1,000-2,000 people", "one thousand to two thousand people"),
        ("a 1,500K budget", "a fifteen hundred thousand budget"),
        ("1/1,000", "one one thousandth"),
        ("1,000e5", "one thousand times ten to the five"),
        (
            "1,234,567 people",
            "one million two hundred thirty four thousand five hundred sixty seven people",
        ),
        # Commas that do not group digits are not part of a number.
        ("pick 1,2,3 now", "pick one two three now"),
        ("In 1995, 30 came", "in one thousand nine hundred ninety five thirty came"),
    ],
)
def test_pipeline_reads_comma_grouped_numbers(input_text, expected):
    assert TextPreprocessor()(input_text) == expected


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        # A comma alone used to match as a number and raise ValueError.
        ("We accept $, € and £.", "we accept and"),
        ("Units are kg, % and m.", "units are kg and m"),
        # Small floats used to reach int() in exponent form ("1e-05").
        ("0.00001% of cases", "zero point zero zero zero zero one percent of cases"),
        ("0.00005 ms", "zero point zero zero zero zero five milliseconds"),
    ],
)
def test_pipeline_does_not_raise_on_symbols_or_small_floats(input_text, expected):
    assert TextPreprocessor()(input_text) == expected


def test_digits_attached_to_a_letter_stay_whole():
    # These used to be split after the first digit ("x8six", "h1zero").
    pp = TextPreprocessor(keep_punctuation=".")
    assert pp("x86, H100 and v2.0") == "x86 h100 and v2.0"
