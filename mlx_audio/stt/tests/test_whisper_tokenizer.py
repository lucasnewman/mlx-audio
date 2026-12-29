import unittest

from mlx_audio.stt.models.whisper.decoding import get_suppress_tokens
from mlx_audio.stt.models.whisper.whisper import HFTokenizerWrapper

EOT = 50257


class VocabTokenizer:
    """Mimics HF Whisper tokenizers: missing tokens map to unk, which is eot."""

    eos_token_id = EOT

    def __init__(self, extra_tokens):
        self.vocab = {
            "<|endoftext|>": EOT,
            "<|startoftranscript|>": 50258,
            "<|translate|>": 50358,
            "<|transcribe|>": 50359,
            "<|startoflm|>": 50360,
            "<|startofprev|>": 50361,
            **extra_tokens,
        }

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, EOT)

    def convert_ids_to_tokens(self, token_id):
        return {i: t for t, i in self.vocab.items()}[token_id]


class TestHFTokenizerWrapper(unittest.TestCase):
    def test_non_speech_tokens_skips_empty_seed_encodings(self):
        class EmptySeedTokenizer:
            def encode(self, text, add_special_tokens=False):
                if text in {" -", " '"}:
                    return []
                return [101]

        tokenizer = HFTokenizerWrapper(EmptySeedTokenizer(), multilingual=False)

        self.assertEqual(tokenizer.non_speech_tokens, (101,))

    def test_non_speech_tokens_skips_empty_miscellaneous_encodings(self):
        miscellaneous = set("♩♪♫♬♭♮♯")

        class EmptyMiscellaneousTokenizer:
            def encode(self, text, add_special_tokens=False):
                if text.strip() in miscellaneous:
                    return []
                return [101]

        tokenizer = HFTokenizerWrapper(
            EmptyMiscellaneousTokenizer(), multilingual=False
        )

        self.assertEqual(tokenizer.non_speech_tokens, (101,))

    def test_missing_timestamp_range_keeps_text_tokens(self):
        class TextTokenizer(VocabTokenizer):
            def __len__(self):
                return EOT + 6

            def decode(self, tokens, skip_special_tokens=False):
                return "".join(map(str, tokens))

        for missing in (0, None, EOT):
            with self.subTest(missing=missing):
                hf = TextTokenizer({"<|0.00|>": missing})
                tokenizer = HFTokenizerWrapper(hf, multilingual=False)

                self.assertEqual(tokenizer.decode([0, 42]), "042")
                self.assertEqual(tokenizer.timestamp_begin, len(hf))

    def test_missing_timestamp_range_excludes_sampled_control_tokens(self):
        class MissingMarkers(VocabTokenizer):
            def __len__(self):
                return 51865

            def decode(self, tokens, skip_special_tokens=False):
                pieces = {0: "!", 42: "Hello", 50363: "<|notimestamps|>"}
                return "".join(pieces[t] for t in tokens)

        # The model can still emit the control ID when both lookups fail.
        for missing in (0, None, EOT):
            with self.subTest(missing=missing):
                hf = MissingMarkers({"<|0.00|>": missing, "<|notimestamps|>": missing})
                tokenizer = HFTokenizerWrapper(hf)

                self.assertEqual(tokenizer.decode([50363, 42, 0]), "Hello!")

    def test_timestamp_range_starts_at_zero_seconds(self):
        tokenizer = HFTokenizerWrapper(VocabTokenizer({"<|0.00|>": 50364}))

        self.assertEqual(tokenizer.timestamp_begin, 50364)

    def test_no_speech_uses_nocaptions_in_pre_v3_vocabulary(self):
        # tiny...large-v2 vocabularies name this token <|nocaptions|>
        tokenizer = HFTokenizerWrapper(VocabTokenizer({"<|nocaptions|>": 50362}))

        self.assertEqual(tokenizer.no_speech, 50362)
        self.assertNotIn(EOT, get_suppress_tokens(tokenizer, []))

    def test_no_speech_uses_nospeech_in_v3_vocabulary(self):
        tokenizer = HFTokenizerWrapper(VocabTokenizer({"<|nospeech|>": 50363}))

        self.assertEqual(tokenizer.no_speech, 50363)

    def test_missing_no_speech_token_without_unk_is_none(self):
        class NoUnkTokenizer(VocabTokenizer):
            def convert_tokens_to_ids(self, token):
                return self.vocab.get(token)

        tokenizer = HFTokenizerWrapper(NoUnkTokenizer({}))

        self.assertIsNone(tokenizer.no_speech)

    def test_missing_no_speech_token_does_not_suppress_eot(self):
        tokenizer = HFTokenizerWrapper(VocabTokenizer({}))

        self.assertIsNone(tokenizer.no_speech)
        self.assertNotIn(EOT, get_suppress_tokens(tokenizer, []))


if __name__ == "__main__":
    unittest.main()
