import unittest

from mlx_audio.tts.models.melotts.text import text_normalize


class TestMeloTTSCurrencyNormalization(unittest.TestCase):
    def test_scaled_and_leading_decimal_amounts(self):
        cases = [
            ("It costs $1.5 million.", "it costs one point five million dollars."),
            ("$1.5-million", "one point five million dollars"),
            ("$.5-million", "zero point five million dollars"),
            ("a $3-million-dollar home", "a three million-dollar home"),
            ("$2 billion", "two billion dollars"),
            ("$5M budget", "five million dollars budget"),
            ("$5K budget", "five thousand dollars budget"),
            ("$5B budget", "five billion dollars budget"),
            ("$5bn budget", "five billion dollars budget"),
            (
                "$1,250 thousand",
                "one thousand two hundred fifty thousand dollars",
            ),
            (
                "a $3 million-dollar home",
                "a three million-dollar home",
            ),
            ("a $1 million dollar home", "a one million dollar home"),
            ("a $3 million dollars budget", "a three million dollars budget"),
            ("$2 million-dollars", "two million-dollars"),
            ("£3 million-pound deal", "three million-pound deal"),
            ("$4  trillion", "four trillion dollars"),
            ("$.50", "fifty cents"),
            ("$.5", "fifty cents"),
            ("$.05", "five cents"),
            ("£2 billion", "two billion pounds sterling"),
            ("£5m sterling", "five million pounds sterling"),
            ("£2 billion sterling.", "two billion pounds sterling."),
            ("£2 billion pounds sterling", "two billion pounds sterling"),
            ("€2 billion", "two billion euros"),
            ("¥2 billion", "two billion yen"),
            ("£.50", "fifty pence"),
            ("€.50", "fifty cents"),
            ("¥.50", "fifty sen"),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(text_normalize(text), expected)

    def test_percent_sign_is_spoken(self):
        cases = [
            ("Save 50% today.", "save fifty percent today."),
            ("50%OFF", "fifty percent off"),
            ("100%cotton", "one hundred percent cotton"),
            ("50%50%", "fifty percent fifty percent"),
            ("It rose 3.05%.", "it rose three point zero five percent."),
            ("a 5 % share", "a five percent share"),
            ("-2% to 1,200%", "minus two percent to one thousand two hundred percent"),
            ("20%-30%", "twenty percent-thirty percent"),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(text_normalize(text), expected)

    def test_plain_amounts_are_unchanged(self):
        cases = [
            ("$5", "five dollars"),
            ("$1", "one dollar"),
            ("$3.50", "three dollars fifty cents"),
            ("$5-$10", "five dollars-ten dollars"),
            (
                "$1,234.56",
                "one thousand two hundred thirty four dollars fifty six cents",
            ),
            ("$0.05", "five cents"),
            ("$0.002", "zero point zero zero two dollars"),
            ("£1", "one pound sterling"),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(text_normalize(text), expected)


if __name__ == "__main__":
    unittest.main()
