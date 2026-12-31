"""Text front end: what the model reads for each language.

Libra reads ordinary written text (numbers, dates, units and symbols included), so most languages pass through as
written. A few steps cover what written text alone gets wrong:

  en  names, brands and loanwords from a curated lexicon, and abbreviations said letter by letter, become /IPA/
      hints the model was trained to read: "Porsche" -> /pˈɔɹʃə/, "NIH" -> /ˌɛnˌaɪˈeɪtʃ/
  ja  kanji and numbers become their hiragana reading (pyopenjtalk): a kanji's reading depends on the word
  zh  rare multi-character tokens are read character by character
  ar  a fully vowelled sentence is read without its vowel marks; numbers are read from words
  v2  conservative, evidence-backed normalization of forms the 0.3B model misreads (phone numbers, inner-zero
      codes, locale thousands, comma decimals, misread units/versions/fractions/ranges, and unambiguous
      abbreviations); ambiguous forms and ordinary prose stay byte-identical.

Long text is split at sentence ends into utterances of at most ``MAX_SECONDS`` of speech. With language "auto" each
sentence is read in the language of its script (``language_runs``), so one text can mix languages.
"""

from __future__ import annotations

import json
import re
import unicodedata
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .config import Config
from .prompt import Tokenizer

MAX_SECONDS = 20.0

# ------------------------------------------------------------------------------------------------ English
ARPA_IPA = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "EH": "ɛ",
    "ER": "ɜɹ",
    "EY": "eɪ",
    "IH": "ɪ",
    "IY": "i",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "UH": "ʊ",
    "UW": "u",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "g",
    "HH": "h",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}
UNSTRESSED = {"AH": "ə", "ER": "əɹ"}
STRESS = {"1": "ˈ", "2": "ˌ", "0": ""}
VOWELS = {
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
}
LETTER_ARPA = {
    "A": "EY",
    "B": "B IY",
    "C": "S IY",
    "D": "D IY",
    "E": "IY",
    "F": "EH F",
    "G": "JH IY",
    "H": "EY CH",
    "I": "AY",
    "J": "JH EY",
    "K": "K EY",
    "L": "EH L",
    "M": "EH M",
    "N": "EH N",
    "O": "OW",
    "P": "P IY",
    "Q": "K Y UW",
    "R": "AA R",
    "S": "EH S",
    "T": "T IY",
    "U": "Y UW",
    "V": "V IY",
    "W": "D AH B AH L Y UW",
    "X": "EH K S",
    "Y": "W AY",
    "Z": "Z IY",
}
LEX_WORD = re.compile(
    r"[^\W\d_]+(?:['’][^\W\d_]+)*"
)  # letters of any script: Dvořák, Hermès, d'Alene
LEX_GAP = re.compile(
    r"[ \-‐]"
)  # between the words of a multi-word entry: Yves Saint Laurent, Coca-Cola
ACRONYM = re.compile(r"([A-Z]{2,6})((?:['’]?s)?)")
TAG = re.compile(r"<[^<>]{1,40}>")


def outside_tags(text: str, fn: Callable[[str], str]) -> str:
    """``fn`` applied to the text between inline tags (<laugh>, <short pause>, ...); the tags as written."""
    out, p = [], 0
    for m in TAG.finditer(text):
        out += [fn(text[p : m.start()]), m.group(0)]
        p = m.end()
    return "".join(out + [fn(text[p:])])


def arpa_to_ipa(pron: str) -> str:
    """ARPAbet -> the hint IPA: one symbol per phone, the stress mark right before the stressed vowel."""
    out = []
    for ph in pron.split():
        base, st = ph.rstrip("012"), ph[len(ph.rstrip("012")) :]
        out.append(
            STRESS.get(st, "")
            + (UNSTRESSED[base] if st == "0" and base in UNSTRESSED else ARPA_IPA[base])
        )
    return "".join(out)


def spell_arpa(letters: str, suffix: str = "") -> str:
    """ARPAbet of an abbreviation said letter by letter (the last letter stressed); a plural / possessive s ends in Z."""
    out = []
    for i, c in enumerate(letters):
        ph = LETTER_ARPA[c].split()
        v = next(j for j, x in enumerate(ph) if x in VOWELS)
        out += [
            (
                x
                + ("1" if i == len(letters) - 1 and j == v else "2" if j == v else "0")
                if x in VOWELS
                else x
            )
            for j, x in enumerate(ph)
        ]
    return " ".join(out + (["Z"] if suffix else []))


def fold(word: str) -> str:
    return (
        unicodedata.normalize("NFKD", word.replace("’", "'"))
        .encode("ascii", "ignore")
        .decode()
        .lower()
    )


class EnglishLexicon:
    """Whole-word matches, longest entry first; case and accents folded unless an entry is marked ``exact`` (Visa,
    Puma: also common words). A trailing 's adds the plural ending; a one-word entry may be said as several words
    (WWII). Abbreviations from the letter list are hinted letter by letter where they are written in capitals in
    mixed-case text."""

    def __init__(self, lexicon: str, acronyms: str):
        self.acronyms: Dict[str, bool] = (
            {}
        )  # abbreviation -> one hint for the whole (joined) instead of one per letter
        for line in open(acronyms, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                name, *form = line.split()
                self.acronyms[name] = form == ["joined"]
        self.entries: Dict[tuple, List[List[str]]] = {}
        for line in open(lexicon, encoding="utf-8"):
            if not line.strip() or line.startswith("#"):
                continue
            name, arpa, case = line.rstrip("\n").split("\t")[:3]
            words = LEX_WORD.findall(name)
            key = (
                ("exact",) + tuple(words)
                if case == "exact"
                else tuple(fold(w) for w in words)
            )
            self.entries[key] = [p.split() for p in arpa.split("|")]
        self.longest = max(len(k) for k in self.entries)

    def spelled(self, word: str, text: str) -> Optional[List[str]]:
        m = ACRONYM.fullmatch(word)
        if not m or m.group(1) not in self.acronyms:
            return None
        letters = [c for c in text if c.isalpha()]
        if (
            letters and sum(c.isupper() for c in letters) / len(letters) > 0.5
        ):  # a heading or shouting: as written
            return None
        name, suffix = m.groups()
        if self.acronyms[name]:
            return [arpa_to_ipa(spell_arpa(name, suffix))]
        return [
            arpa_to_ipa(spell_arpa(c, suffix if i == len(name) - 1 else ""))
            for i, c in enumerate(name)
        ]

    def lookup(self, words: Sequence[str]) -> Optional[List[str]]:
        tries = [(list(words), None)]
        if re.search(r"['’]s$", words[-1]):
            tries.append((list(words[:-1]) + [words[-1][:-2]], "s"))
        for ws, suffix in tries:
            prons = self.entries.get(("exact",) + tuple(ws)) or self.entries.get(
                tuple(fold(w) for w in ws)
            )
            if prons:
                prons = [list(p) for p in prons]
                if suffix:
                    last = prons[-1][-1].rstrip("012")
                    prons[-1] += (
                        ["IH0", "Z"]
                        if last in ("S", "Z", "SH", "ZH", "CH", "JH")
                        else (["S"] if last in ("P", "T", "K", "F", "TH") else ["Z"])
                    )
                return [arpa_to_ipa(" ".join(p)) for p in prons]
        return None

    def apply(self, text: str) -> str:
        return outside_tags(text, self._apply)

    def _apply(self, text: str) -> str:
        text = re.sub(r"\blibra(\s+)tts\b", r"Libra\1TTS", text, flags=re.I)
        text = re.sub(r"\btts\b", "TTS", text, flags=re.I)
        toks, out, pos, i = list(LEX_WORD.finditer(text)), [], 0, 0
        while i < len(toks):
            for n in range(min(self.longest, len(toks) - i), 0, -1):
                seq = toks[i : i + n]
                if all(
                    LEX_GAP.fullmatch(text[a.end() : b.start()])
                    for a, b in zip(seq, seq[1:])
                ):
                    ipa = self.lookup([t.group(0) for t in seq]) or (
                        self.spelled(seq[0].group(0), text) if n == 1 else None
                    )
                    if ipa:
                        break
            else:
                i += 1
                continue
            out.append(text[pos : seq[0].start()])
            if len(seq) == 1:
                out.append(" ".join("/" + p + "/" for p in ipa))
            else:
                for j, (t, p) in enumerate(zip(seq, ipa)):
                    out += ([text[seq[j - 1].end() : t.start()]] if j else []) + [
                        "/" + p + "/"
                    ]
            pos, i = seq[-1].end(), i + n
        return "".join(out + [text[pos:]])


# ------------------------------------------------------------------------------------------------ Japanese
NUM = re.compile(r"[０-９．]+")
HALF = {
    c: c - 0xFEE0
    for c in list(range(0xFF10, 0xFF1A))
    + list(range(0xFF21, 0xFF3B))
    + list(range(0xFF41, 0xFF5B))
}
HAN = re.compile(r"[㐀-鿿豈-﫿々]")
# runs handed to OpenJTalk: Japanese script, digits and the punctuation between them (Latin text stays as written)
JA_RUN = re.compile(
    r"[぀-ヿㇰ-ㇿ㐀-鿿豈-﫿々〆〇ー0-9０-９.．,，、。・「」『』（）！？〜…%％]+"
)


def _hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def _reading(read: str, pron: str) -> str:
    """The dictionary reading unless the spoken one differs beyond long-vowel marks (counters: 三本 -> さんぼん)."""
    pron = pron.replace("’", "")
    if len(read) == len(pron) and all(r == p or p == "ー" for r, p in zip(read, pron)):
        return read
    return pron


def _kana_run(run: str) -> str:
    import pyopenjtalk

    nf = lambda x: unicodedata.normalize("NFKC", x)  # noqa: E731
    out, p = [], 0
    for n in pyopenjtalk.run_frontend(run):
        s = n["string"]
        orig = (
            run[p : p + len(s)] if p >= 0 and nf(run[p : p + len(s)]) == nf(s) else None
        )
        p = p + len(s) if orig is not None else -1
        if (HAN.search(s) or NUM.fullmatch(s)) and n["read"] not in ("", "*", "、"):
            out.append(_hira(_reading(n["read"], n["pron"])))
        else:
            out.append(orig if orig is not None else s.translate(HALF))
    return "".join(out)


def _kana_long(run: str, limit: int = 300) -> str:
    out = []
    while (
        run
    ):  # OpenJTalk fails on very long runs: pieces of <= limit characters, cut after 。！？ or 、
        k = (
            len(run)
            if len(run) <= limit
            else max(run.rfind(c, 0, limit) for c in "。！？、") + 1 or limit
        )
        out.append(_kana_run(run[:k]))
        run = run[k:]
    return "".join(out)


def to_kana(text: str) -> str:
    """Every kanji or number word as its reading in hiragana; kana, punctuation, Latin text and tags as written."""

    def seg(t):
        return JA_RUN.sub(
            lambda m: (
                _kana_long(m.group(0))
                if HAN.search(m.group(0)) or re.search(r"[0-9０-９]", m.group(0))
                else m.group(0)
            ),
            t,
        )

    return outside_tags(text, seg)


# ------------------------------------------------------------------------------------------------ Chinese
def is_han_multichar(s: str) -> bool:
    return len(s) > 1 and all("一" <= c <= "鿿" for c in s)


class ChineseSplit:
    def __init__(self, path: str, tok: Tokenizer):
        self.rare, self.tok, self._pieces = (
            frozenset(json.load(open(path))["ids"]),
            tok,
            {},
        )

    def __call__(self, ids: Sequence[int]) -> List[int]:
        """Template ids with every rare multi-character token of the text part replaced by its characters."""
        a, out = list(ids), []
        for t in a[3:-5]:
            if t in self.rare:
                if t not in self._pieces:
                    s = self.tok.token_text(t)
                    self._pieces[t] = (
                        [i for c in s for i in self.tok.piece_ids(c)]
                        if is_han_multichar(s)
                        else None
                    )
                if self._pieces[t] is not None:
                    out += self._pieces[t]
                    continue
            out.append(t)
        return a[:3] + out + a[-5:]


# ------------------------------------------------------------------------------------------------ Arabic
# Fully vowelled text (tashkeel on most letters, as in religious text, poetry and school books) is almost absent from
# the training text, and the model reads it badly; ordinary text with an occasional mark (tanween, shadda) it reads
# well. So only a heavily vowelled sentence loses its marks. Numbers are read from words, not digits.
AR_LETTER = re.compile(r"[\u0621-\u064a\u066e-\u06d3]")
AR_MARK = re.compile(
    r"[\u0610-\u061a\u064b-\u0652\u0656-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]"
)  # vowel and Quranic marks
AR_HEAVY = 0.3  # marks per letter above which a sentence counts as vowelled
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬٪", "01234567890123456789.,%")
AR_ONES = [
    "صفر",
    "واحد",
    "اثنين",
    "ثلاثة",
    "أربعة",
    "خمسة",
    "ستة",
    "سبعة",
    "ثمانية",
    "تسعة",
]
AR_TENS = [
    "",
    "عشرة",
    "عشرين",
    "ثلاثين",
    "أربعين",
    "خمسين",
    "ستين",
    "سبعين",
    "ثمانين",
    "تسعين",
]
AR_HUNDREDS = [
    "",
    "مئة",
    "مئتين",
    "ثلاثمئة",
    "أربعمئة",
    "خمسمئة",
    "ستمئة",
    "سبعمئة",
    "ثمانمئة",
    "تسعمئة",
]
AR_SCALES = [
    (10**9, "مليار", "مليارين", "مليارات", "مليارًا"),
    (10**6, "مليون", "مليونين", "ملايين", "مليونًا"),
    (1000, "ألف", "ألفين", "آلاف", "ألفًا"),
]
AR_PHONE = re.compile(
    r"(?<![\w.,])(?:\+\d[\d\- ]{5,}\d|0\d{6,}|\d{2,4}(?:-\d{2,4}){2,})(?![\w])"
)
AR_TIME = re.compile(r"(?<![\w:])([01]?\d|2[0-3]):([0-5]\d)(?![\w:])")
AR_NUMBER = re.compile(
    r"(?<![A-Za-z\d.,])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s?(%))?(?![A-Za-z\d])"
)


def _ar_below_1000(n: int) -> List[str]:
    h, r = divmod(n, 100)
    words = [AR_HUNDREDS[h]] if h else []
    if r == 11:
        words.append("أحد عشر")
    elif r == 12:
        words.append("اثني عشر")
    elif 13 <= r <= 19:
        words.append(AR_ONES[r - 10] + " عشر")
    elif r:
        t, u = divmod(r, 10)
        words += [AR_ONES[u]] * bool(u) + [AR_TENS[t]] * bool(t)
    return words


def arabic_number(n: int) -> str:
    """A whole number in words, in the form used in speech (اثنين, عشرين, ألفين): 2010 -> ألفين وعشرة."""
    if n == 0:
        return AR_ONES[0]
    words = []
    for size, one, two, few, many in AR_SCALES:
        m, n = divmod(n, size)
        if m == 1:
            words.append(one)
        elif m == 2:
            words.append(two)
        elif m:
            noun = few if 3 <= m % 100 <= 10 else many if m % 100 > 10 else one
            words.append(" و".join(_ar_below_1000(m)) + " " + noun)
    words += _ar_below_1000(n)
    return " و".join(words)


def arabic_numbers(text: str) -> str:
    """Digits (Western or Arabic-Indic) in words: phone numbers digit by digit (comma-grouped), times, decimals, percentages."""
    text = text.translate(AR_DIGITS)

    def phone(m):
        raw = m.group(0)
        d = re.sub(r"\D", "", raw)
        if (
            len(d) < 9 and raw[0] not in "+0"
        ):  # 2010-03-15 is a date, not a phone number
            return raw
        if re.fullmatch(r"(?:19|20)\d{2}-\d{2}-\d{2}", raw):
            return raw
        groups = [g for g in re.split(r"[\s\-()]+", raw.lstrip("+")) if g]
        if len(groups) == 1 and len(groups[0]) >= 7:
            g0 = groups[0]
            groups = (
                [g0[:3], g0[3:6], g0[6:]]
                if len(g0) <= 10
                else [g0[:3], g0[3:7], g0[7:]]
            )
        prefix = "زائد " if raw.startswith("+") else ""
        return prefix + "، ".join(" ".join(AR_ONES[int(x)] for x in g) for g in groups)

    def time(m):
        h, mi = int(m.group(1)), int(m.group(2))
        tail = (
            ""
            if mi == 0
            else (
                " والربع"
                if mi == 15
                else " والنصف" if mi == 30 else f" و{arabic_number(mi)} دقيقة"
            )
        )
        return arabic_number(h) + tail

    def number(m):
        whole = m.group(1).replace(",", "")
        if len(whole) > 12:
            return " ".join(AR_ONES[int(d)] for d in whole)
        out = arabic_number(int(whole))
        if m.group(2):
            frac = m.group(2)
            out += " فاصلة " + (
                " ".join(AR_ONES[int(d)] for d in frac)
                if len(frac) > 3 or frac.startswith("0")
                else arabic_number(int(frac))
            )
        return out + (" بالمئة" if m.group(3) else "")

    return AR_NUMBER.sub(number, AR_TIME.sub(time, AR_PHONE.sub(phone, text)))


def arabic(text: str) -> str:
    """Arabic as the model reads it: a heavily vowelled sentence without its marks, numbers in words."""

    def sentence(m):
        s = m.group(0)
        if len(AR_MARK.findall(s)) > AR_HEAVY * max(1, len(AR_LETTER.findall(s))):
            s = unicodedata.normalize("NFC", s).replace(
                "\u0671", "\u0627"
            )  # alef wasla
            s = AR_MARK.sub("", s).replace("\u0640", "")  # and tatweel
        return s

    return arabic_numbers(SENT.sub(sentence, text))


# ------------------------------------------------------------------------------------------------ Front End v2
# Conservative, evidence-backed rules for forms misread by released Libra 0.3B
# (outputs/stress/v1/scores/scores.jsonl, outputs/stress/VOTES_picked.txt, outputs/reliability/report_v1).
# Design invariant: zero external dependencies; ambiguous forms and bn/pa stay byte-identical.

_V2_DIGITS: Dict[str, Tuple[str, ...]] = {
    "en": (
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    ),
    "de": (
        "null",
        "eins",
        "zwei",
        "drei",
        "vier",
        "fünf",
        "sechs",
        "sieben",
        "acht",
        "neun",
    ),
    "fr": (
        "zéro",
        "un",
        "deux",
        "trois",
        "quatre",
        "cinq",
        "six",
        "sept",
        "huit",
        "neuf",
    ),
    "es": (
        "cero",
        "uno",
        "dos",
        "tres",
        "cuatro",
        "cinco",
        "seis",
        "siete",
        "ocho",
        "nueve",
    ),
    "it": (
        "zero",
        "uno",
        "due",
        "tre",
        "quattro",
        "cinque",
        "sei",
        "sette",
        "otto",
        "nove",
    ),
    "pt": (
        "zero",
        "um",
        "dois",
        "três",
        "quatro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
    ),
    "ru": (
        "ноль",
        "один",
        "два",
        "три",
        "четыре",
        "пять",
        "шесть",
        "семь",
        "восемь",
        "девять",
    ),
    "ar": tuple(AR_ONES),
    "hi": ("शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ"),
    "ur": ("صفر", "ایک", "دو", "تین", "چار", "پانچ", "چھ", "سات", "آٹھ", "نو"),
    "id": (
        "nol",
        "satu",
        "dua",
        "tiga",
        "empat",
        "lima",
        "enam",
        "tujuh",
        "delapan",
        "sembilan",
    ),
    "zh": ("零", "一", "二", "三", "四", "五", "六", "七", "八", "九"),
    "ja": (
        "ゼロ",
        "イチ",
        "ニ",
        "サン",
        "ヨン",
        "ゴ",
        "ロク",
        "ナナ",
        "ハチ",
        "キュウ",
    ),
    "ko": ("공", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"),
}

_V2_PLUS: Dict[str, str] = {
    "en": "plus ",
    "de": "plus ",
    "fr": "plus ",
    "es": "más ",
    "it": "più ",
    "pt": "mais ",
    "ru": "плюс ",
    "ar": "زائد ",
    "hi": "प्लस ",
    "ur": "پلس ",
    "id": "plus ",
    "zh": "加",
    "ja": "プラス",
    "ko": "플러스 ",
}

_V2_DECIMAL_WORD: Dict[str, str] = {
    "en": "point",
    "de": "Komma",
    "fr": "virgule",
    "es": "coma",
    "it": "virgola",
    "pt": "vírgula",
    "ru": "точка",
    "ar": "نقطة",
    "hi": "दशमलव",
    "ur": "اشاریہ",
    "id": "koma",
    "zh": "点",
    "ja": "点",
    "ko": "점",
}

_V2_VERSION_WORD: Dict[str, Tuple[str, str]] = {
    "en": ("version", "point"),
    "de": ("Version", "Punkt"),
    "fr": ("version", "point"),
    "es": ("versión", "punto"),
    "it": ("versione", "punto"),
    "pt": ("versão", "ponto"),
    "ru": ("версия", "точка"),
    "ar": ("الإصدار", "نقطة"),
    "hi": ("वर्ज़न", "दशमलव"),
    "ur": ("ورژن", "اشاریہ"),
    "id": ("versi", "titik"),
    "zh": ("版本", "点"),
    "ja": ("バージョン", "ドット"),
    "ko": ("버전", "점"),
}

_V2_RANGE_TO: Dict[str, str] = {
    "en": " to ",
    "de": " bis ",
    "fr": " à ",
    "es": " a ",
    "it": " a ",
    "pt": " a ",
    "ru": " до ",
    "ar": " إلى ",
    "hi": " से ",
    "ur": " سے ",
    "id": " sampai ",
    "zh": "到",
    "ja": "から",
    "ko": "에서 ",
}


def _spell_digits(s: str, lang: str) -> str:
    digs = _V2_DIGITS[lang]
    sep = "" if lang == "zh" else ("・" if lang == "ja" else " ")
    return sep.join(digs[int(c)] for c in s if c.isdecimal())


# --- Pure-stdlib cardinal spellers for case-/gender-invariant integers (0 .. 999,999,999) ---


def _en_int(n: int) -> str:
    ones = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ]
    tens = [
        "",
        "",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    ]
    if n < 20:
        return ones[n]
    if n < 100:
        t, u = divmod(n, 10)
        return tens[t] + (f"-{ones[u]}" if u else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{ones[h]} hundred" + (f" {_en_int(r)}" if r else "")
    for scale, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= scale:
            q, r = divmod(n, scale)
            return f"{_en_int(q)} {name}" + (f" {_en_int(r)}" if r else "")
    return str(n)


def _de_int(n: int) -> str:
    ones = [
        "null",
        "eins",
        "zwei",
        "drei",
        "vier",
        "fünf",
        "sechs",
        "sieben",
        "acht",
        "neun",
        "zehn",
        "elf",
        "zwölf",
        "dreizehn",
        "vierzehn",
        "fünfzehn",
        "sechzehn",
        "siebzehn",
        "achtzehn",
        "neunzehn",
    ]
    tens = [
        "",
        "",
        "zwanzig",
        "dreißig",
        "vierzig",
        "fünfzig",
        "sechzig",
        "siebzig",
        "achtzig",
        "neunzig",
    ]
    if n < 20:
        return ones[n]
    if n < 100:
        t, u = divmod(n, 10)
        if u == 0:
            return tens[t]
        u_w = "ein" if u == 1 else ones[u]
        return f"{u_w}und{tens[t]}"
    if n < 1000:
        h, r = divmod(n, 100)
        h_w = "ein" if h == 1 else ones[h]
        return f"{h_w}hundert" + (_de_int(r) if r else "")
    if n < 10**6:
        q, r = divmod(n, 1000)
        # "eins" loses its s before "tausend": einhunderteintausend
        q_w = _de_int(q).removesuffix("s") if q % 100 == 1 else _de_int(q)
        return f"{q_w}tausend" + (_de_int(r) if r else "")
    q, r = divmod(n, 10**6)
    q_w = "eine Million" if q == 1 else f"{_de_int(q)} Millionen"
    return q_w + (f" {_de_int(r)}" if r else "")


def _fr_int(n: int) -> str:
    ones = [
        "zéro",
        "un",
        "deux",
        "trois",
        "quatre",
        "cinq",
        "six",
        "sept",
        "huit",
        "neuf",
        "dix",
        "onze",
        "douze",
        "treize",
        "quatorze",
        "quinze",
        "seize",
        "dix-sept",
        "dix-huit",
        "dix-neuf",
    ]
    tens = ["", "", "vingt", "trente", "quarante", "cinquante", "soixante"]
    if n < 20:
        return ones[n]
    if n < 70:
        t, u = divmod(n, 10)
        if u == 0:
            return tens[t]
        return f"{tens[t]} et un" if u == 1 else f"{tens[t]}-{ones[u]}"
    if n < 80:
        u = n - 60
        return "soixante et onze" if u == 11 else f"soixante-{ones[u]}"
    if n < 100:
        u = n - 80
        return "quatre-vingts" if u == 0 else f"quatre-vingt-{ones[u]}"
    if n < 1000:
        h, r = divmod(n, 100)
        base = (
            "cent" if h == 1 else (f"{ones[h]} cents" if r == 0 else f"{ones[h]} cent")
        )
        return base + (f" {_fr_int(r)}" if r else "")
    if n < 10**6:
        q, r = divmod(n, 1000)
        q_w = _fr_int(q)
        if q_w.endswith(("vingts", "cents")):
            q_w = q_w[:-1]
        base = "mille" if q == 1 else f"{q_w} mille"
        return base + (f" {_fr_int(r)}" if r else "")
    q, r = divmod(n, 10**6)
    base = "un million" if q == 1 else f"{_fr_int(q)} millions"
    return base + (f" {_fr_int(r)}" if r else "")


def _it_int(n: int) -> str:
    ones = [
        "zero",
        "uno",
        "due",
        "tre",
        "quattro",
        "cinque",
        "sei",
        "sette",
        "otto",
        "nove",
        "dieci",
        "undici",
        "dodici",
        "tredici",
        "quattordici",
        "quindici",
        "sedici",
        "diciassette",
        "diciotto",
        "diciannove",
    ]
    tens = [
        "",
        "",
        "venti",
        "trenta",
        "quaranta",
        "cinquanta",
        "sessanta",
        "settanta",
        "ottanta",
        "novanta",
    ]
    if n < 20:
        return ones[n]
    if n < 100:
        t, u = divmod(n, 10)
        if u == 0:
            return tens[t]
        stem = tens[t][:-1] if u in (1, 8) else tens[t]
        u_w = "tré" if u == 3 else ones[u]
        return stem + u_w
    if n < 1000:
        h, r = divmod(n, 100)
        base = "cento" if h == 1 else f"{ones[h]}cento"
        if r and (r // 10 == 8 or r == 8):
            base = base[:-1]
        return base + (_it_int(r) if r else "")
    if n < 10**6:
        q, r = divmod(n, 1000)
        base = "mille" if q == 1 else f"{_it_int(q)}mila"
        return base + (_it_int(r) if r else "")
    q, r = divmod(n, 10**6)
    base = "un milione" if q == 1 else f"{_it_int(q)} milioni"
    return base + (f" {_it_int(r)}" if r else "")


def _es_int(n: int) -> str:
    ones = [
        "cero",
        "uno",
        "dos",
        "tres",
        "cuatro",
        "cinco",
        "seis",
        "siete",
        "ocho",
        "nueve",
        "diez",
        "once",
        "doce",
        "trece",
        "catorce",
        "quince",
        "dieciséis",
        "diecisiete",
        "dieciocho",
        "diecinueve",
        "veinte",
        "veintiuno",
        "veintidós",
        "veintitrés",
        "veinticuatro",
        "veinticinco",
        "veintiséis",
        "veintisiete",
        "veintiocho",
        "veintinueve",
    ]
    tens = [
        "",
        "",
        "",
        "treinta",
        "cuarenta",
        "cincuenta",
        "sesenta",
        "setenta",
        "ochenta",
        "noventa",
    ]
    hunds = [
        "",
        "ciento",
        "doscientos",
        "trescientos",
        "cuatrocientos",
        "quinientos",
        "seiscientos",
        "setecientos",
        "ochocientos",
        "novecientos",
    ]
    if n < 30:
        return ones[n]
    if n < 100:
        t, u = divmod(n, 10)
        return tens[t] + (f" y {ones[u]}" if u else "")
    if n == 100:
        return "cien"
    if n < 1000:
        h, r = divmod(n, 100)
        return hunds[h] + (f" {_es_int(r)}" if r else "")

    def _short_uno(q: int) -> str:
        # "uno" becomes "un" before "mil" and "millones": veintiún mil, treinta y un mil
        w = _es_int(q)
        return re.sub(r"uno$", "un", w.replace("veintiuno", "veintiún"))

    if n < 10**6:
        q, r = divmod(n, 1000)
        base = "mil" if q == 1 else f"{_short_uno(q)} mil"
        return base + (f" {_es_int(r)}" if r else "")
    q, r = divmod(n, 10**6)
    base = "un millón" if q == 1 else f"{_short_uno(q)} millones"
    return base + (f" {_es_int(r)}" if r else "")


def _pt_int(n: int) -> str:
    ones = [
        "zero",
        "um",
        "dois",
        "três",
        "quatro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
        "dez",
        "onze",
        "doze",
        "treze",
        "catorze",
        "quinze",
        "dezesseis",
        "dezessete",
        "dezoito",
        "dezenove",
    ]
    tens = [
        "",
        "",
        "vinte",
        "trinta",
        "quarenta",
        "cinquenta",
        "sessenta",
        "setenta",
        "oitenta",
        "noventa",
    ]
    hunds = [
        "",
        "cento",
        "duzentos",
        "trezentos",
        "quatrocentos",
        "quinhentos",
        "seiscentos",
        "setecentos",
        "oitocentos",
        "novecentos",
    ]
    if n < 20:
        return ones[n]
    if n < 100:
        t, u = divmod(n, 10)
        return tens[t] + (f" e {ones[u]}" if u else "")
    if n == 100:
        return "cem"
    if n < 1000:
        h, r = divmod(n, 100)
        return hunds[h] + (f" e {_pt_int(r)}" if r else "")
    if n < 10**6:
        q, r = divmod(n, 1000)
        base = "mil" if q == 1 else f"{_pt_int(q)} mil"
    else:
        q, r = divmod(n, 10**6)
        base = "um milhão" if q == 1 else f"{_pt_int(q)} milhões"
    if not r:
        return base
    join = " e " if (r < 100 or r % 100 == 0) else " "
    return base + join + _pt_int(r)


def _id_int(n: int) -> str:
    ones = [
        "nol",
        "satu",
        "dua",
        "tiga",
        "empat",
        "lima",
        "enam",
        "tujuh",
        "delapan",
        "sembilan",
        "sepuluh",
        "sebelas",
    ]
    if n < 12:
        return ones[n]
    if n < 20:
        return f"{ones[n - 10]} belas"
    if n < 100:
        t, u = divmod(n, 10)
        return f"{ones[t]} puluh" + (f" {ones[u]}" if u else "")
    if n < 1000:
        h, r = divmod(n, 100)
        base = "seratus" if h == 1 else f"{ones[h]} ratus"
        return base + (f" {_id_int(r)}" if r else "")
    if n < 10**6:
        q, r = divmod(n, 1000)
        base = "seribu" if q == 1 else f"{_id_int(q)} ribu"
        return base + (f" {_id_int(r)}" if r else "")
    q, r = divmod(n, 10**6)
    return f"{_id_int(q)} juta" + (f" {_id_int(r)}" if r else "")


def _zh_int(n: int) -> str:
    digs = "零一二三四五六七八九"
    if n == 0:
        return "零"

    def _sec(x: int) -> str:
        out = []
        zero = False
        for div, u in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
            d, x = divmod(x, div)
            if d:
                if zero:
                    out.append("零")
                    zero = False
                if not (div == 10 and d == 1 and not out):
                    out.append(digs[d])
                out.append(u)
            elif out:
                zero = True
        return "".join(out)

    if n < 10000:
        return _sec(n)
    w, r = divmod(n, 10000)
    if r == 0:
        return _zh_int(w) + "万"
    return _zh_int(w) + "万" + ("零" if r < 1000 else "") + _sec(r)


def _ko_int(n: int) -> str:
    digs = "영일이삼사오육칠팔구"
    if n == 0:
        return "영"

    def _sec(x: int) -> str:
        out = []
        for div, u in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
            d, x = divmod(x, div)
            if d:
                if not (d == 1 and div > 1):
                    out.append(digs[d])
                out.append(u)
        return "".join(out)

    if n < 10000:
        return _sec(n)
    m, r = divmod(n, 10000)
    m_w = "만" if m == 1 else f"{_ko_int(m)}만"
    return m_w + (f" {_sec(r)}" if r else "")


def _ja_int(n: int) -> str:
    """Japanese kanji numeral speller with 万 / 億 (e.g. 84500 -> 八万四千五百, 240000 -> 二十四万)."""
    digs = "〇一二三四五六七八九"
    if n == 0:
        return "〇"

    def _sec(x: int) -> str:
        out = []
        for div, u in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
            d, x = divmod(x, div)
            if d:
                if not (d == 1 and div > 1):
                    out.append(digs[d])
                out.append(u)
        return "".join(out)

    parts = []
    for scale, name in ((10**8, "億"), (10**4, "万")):
        if n >= scale:
            q, n = divmod(n, scale)
            parts.append(_ja_int(q) + name)
    if n:
        parts.append(_sec(n))
    return "".join(parts)


def _ru_int(n: int) -> str:
    """Russian cardinal integer speller (nominative/accusative inanimate, 0 .. 999,999,999)."""
    ones_m = [
        "ноль",
        "один",
        "два",
        "три",
        "четыре",
        "пять",
        "шесть",
        "семь",
        "восемь",
        "девять",
        "десять",
        "одиннадцать",
        "двенадцать",
        "тринадцать",
        "четырнадцать",
        "пятнадцать",
        "шестнадцать",
        "семнадцать",
        "восемнадцать",
        "девятнадцать",
    ]
    ones_f = list(ones_m)
    ones_f[1], ones_f[2] = "одна", "две"
    tens = [
        "",
        "",
        "двадцать",
        "тридцать",
        "сорок",
        "пятьдесят",
        "шестьдесят",
        "семьдесят",
        "восемьдесят",
        "девяносто",
    ]
    hunds = [
        "",
        "сто",
        "двести",
        "триста",
        "четыреста",
        "пятьсот",
        "шестьсот",
        "семьсот",
        "восемьсот",
        "девятьсот",
    ]

    def _below1000(x: int, fem: bool = False) -> List[str]:
        out: List[str] = []
        h, r = divmod(x, 100)
        if h:
            out.append(hunds[h])
        if r >= 20:
            t, u = divmod(r, 10)
            out.append(tens[t])
            if u:
                out.append((ones_f if fem else ones_m)[u])
        elif r:
            out.append((ones_f if fem else ones_m)[r])
        return out

    def _plural(x: int, f1: str, f2: str, f5: str) -> str:
        r100, r10 = x % 100, x % 10
        if 11 <= r100 <= 19:
            return f5
        if r10 == 1:
            return f1
        if 2 <= r10 <= 4:
            return f2
        return f5

    if n == 0:
        return "ноль"
    words: List[str] = []
    m, n = divmod(n, 10**6)
    if m:
        words += _below1000(m, fem=False) + [
            _plural(m, "миллион", "миллиона", "миллионов")
        ]
    k, n = divmod(n, 1000)
    if k:
        words += _below1000(k, fem=True) + [_plural(k, "тысяча", "тысячи", "тысяч")]
    if n:
        words += _below1000(n, fem=False)
    return " ".join(words)


_INT_SPELL: Dict[str, Callable[[int], str]] = {
    "en": _en_int,
    "de": _de_int,
    "fr": _fr_int,
    "it": _it_int,
    "es": _es_int,
    "pt": _pt_int,
    "id": _id_int,
    "zh": _zh_int,
    "ko": _ko_int,
}

# Strict feminine noun allowlist for es/pt hundreds agreement (NEVER infer from bare -a/-as: problemas/mapas/días are masculine!)
_ES_FEM_NEXT = re.compile(
    r"^\s+(?:[a-záéíóúñ]+(?:ciones|siones|dades|tades|tudes|umbres)\b|"
    r"(?:veces|personas|visitas|horas|páginas|piezas|unidades|toneladas|hectáreas|entradas|casas|familias|"
    r"palabras|líneas|calorías|botellas|semanas|millas|libras|ciudades|regiones|acciones|canciones|secciones|"
    r"copias|hojas|flores|sillas|mesas|puertas|ventanas|tiendas|escuelas|empresas|obras|cartas|notas|cuentas|"
    r"ventas|compras|listas|rutas|islas|playas|montañas|estrellas|aves|plantas|especies|clases|partes|noches|"
    r"tardes|mañanas|fechas|edades|vidas|manos|armas|cajas|tazas|dosis|pruebas|muestras|llamadas|citas|fotos|"
    r"imágenes|películas|series|zonas|áreas|tierras|aguas|piedras|frutas|monedas|pesetas)\b)",
    re.I,
)
_PT_FEM_NEXT = re.compile(
    r"^\s+(?!(?:corações|calções)\b)"
    r"(?:[a-zà-ÿ]+(?:ções|sões|dades|tades|tudes|agens)\b|"
    r"(?:vezes|pessoas|visitas|horas|páginas|peças|unidades|toneladas|entradas|casas|famílias|palavras|linhas|"
    r"calorias|garrafas|semanas|milhas|libras|cidades|regiões|ações|canções|seções|cópias|folhas|flores|"
    r"cadeiras|mesas|portas|janelas|lojas|escolas|empresas|obras|cartas|notas|contas|vendas|compras|listas|"
    r"rotas|ilhas|praias|montanhas|estrelas|aves|plantas|espécies|classes|partes|noites|tardes|manhãs|datas|"
    r"idades|vidas|mãos|armas|caixas|xícaras|doses|provas|amostras|chamadas|fotos|imagens|séries|zonas|áreas|"
    r"terras|águas|pedras|frutas|moedas|mulheres|crianças)\b)",
    re.I,
)

# Romance feminine/masculine ordinals (1..20) for es (2.ª/2.º), it (3ª/3º), pt (4ª/4º)
_ES_ORD_F = [
    "",
    "primera",
    "segunda",
    "tercera",
    "cuarta",
    "quinta",
    "sexta",
    "séptima",
    "octava",
    "novena",
    "décima",
    "undécima",
    "duodécima",
    "decimotercera",
    "decimocuarta",
    "decimoquinta",
    "decimosexta",
    "decimoséptima",
    "decimoctava",
    "decimonovena",
    "vigésima",
]
_ES_ORD_M = [
    "",
    "primero",
    "segundo",
    "tercero",
    "cuarto",
    "quinto",
    "sexto",
    "séptimo",
    "octavo",
    "noveno",
    "décimo",
    "undécimo",
    "duodécimo",
    "decimotercero",
    "decimocuarto",
    "decimoquinto",
    "decimosexto",
    "decimoséptimo",
    "decimoctavo",
    "decimonoveno",
    "vigésimo",
]
_IT_ORD_F = [
    "",
    "prima",
    "seconda",
    "terza",
    "quarta",
    "quinta",
    "sesta",
    "settima",
    "ottava",
    "nona",
    "decima",
    "undicesima",
    "dodicesima",
    "tredicesima",
    "quattordicesima",
    "quindicesima",
    "sedicesima",
    "diciassettesima",
    "diciottesima",
    "diciannovesima",
    "ventesima",
]
_IT_ORD_M = [
    "",
    "primo",
    "secondo",
    "terzo",
    "quarto",
    "quinto",
    "sesto",
    "settimo",
    "ottavo",
    "nono",
    "decimo",
    "undicesimo",
    "dodicesimo",
    "tredicesimo",
    "quattordicesimo",
    "quindicesimo",
    "sedicesimo",
    "diciassettesimo",
    "diciottesimo",
    "diciannovesimo",
    "ventesimo",
]
_PT_ORD_F = [
    "",
    "primeira",
    "segunda",
    "terceira",
    "quarta",
    "quinta",
    "sexta",
    "sétima",
    "oitava",
    "nona",
    "décima",
    "décima primeira",
    "décima segunda",
    "décima terceira",
    "décima quarta",
    "décima quinta",
    "décima sexta",
    "décima sétima",
    "décima oitava",
    "décima nona",
    "vigésima",
]
_PT_ORD_M = [
    "",
    "primeiro",
    "segundo",
    "terceiro",
    "quarto",
    "quinto",
    "sexto",
    "sétimo",
    "oitavo",
    "nono",
    "décimo",
    "décimo primeiro",
    "décimo segundo",
    "décimo terceiro",
    "décimo quarto",
    "décimo quinto",
    "décimo sexto",
    "décimo sétimo",
    "décimo oitavo",
    "décimo nono",
    "vigésimo",
]
_RU_ORD_PREP = [
    "",
    "первом",
    "втором",
    "третьем",
    "четвёртом",
    "пятом",
    "шестом",
    "седьмом",
    "восьмом",
    "девятом",
    "десятом",
    "одиннадцатом",
    "двенадцатом",
    "тринадцатом",
    "четырнадцатом",
    "пятнадцатом",
    "шестнадцатом",
    "семнадцатом",
    "восемнадцатом",
    "девятнадцатом",
    "двадцатом",
    "двадцать первом",
]
_RU_ORD_GEN = [
    "",
    "первого",
    "второго",
    "третьего",
    "четвёртого",
    "пятого",
    "шестого",
    "седьмого",
    "восьмого",
    "девятого",
    "десятого",
    "одиннадцатого",
    "двенадцатого",
    "тринадцатого",
    "четырнадцатого",
    "пятнадцатого",
    "шестнадцатого",
    "семнадцатого",
    "восемнадцатого",
    "девятнадцатого",
    "двадцатого",
    "двадцать первого",
]
_ROMAN_VAL = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
    "XI": 11,
    "XII": 12,
    "XIII": 13,
    "XIV": 14,
    "XV": 15,
    "XVI": 16,
    "XVII": 17,
    "XVIII": 18,
    "XIX": 19,
    "XX": 20,
    "XXI": 21,
}


def _es_int_gender(n: int, fem: bool) -> str:
    w = _es_int(n)
    if fem:
        w = re.sub(r"\b(dos|tres|cuatro|seis|sete|ocho|nove)cientos\b", r"\1cientas", w)
        w = re.sub(r"\bquinientos\b", "quinientas", w)
    return w


def _pt_int_gender(n: int, fem: bool) -> str:
    w = _pt_int(n)
    if fem:
        # "milhão" is masculine, so only what follows it agrees with the noun
        millions = re.match(r"(?:.* milh(?:ão|ões))?", w).group()
        rest = w[len(millions) :]
        rest = re.sub(
            r"\b(duzen|trezen|quatrocen|quinhen|seiscen|setecen|oitocen|novecen)tos\b",
            r"\1tas",
            rest,
        )
        rest = re.sub(r"\bum\b", "uma", re.sub(r"\bdois\b", "duas", rest))
        w = millions + rest
    return w


# --- Compiled conservative patterns for Front End v2 ---

# Phone numbers: either +CC with >=7 digits in groups, or 3+ separated groups totaling 9-12 digits (never YYYY-MM-DD)
_V2_PHONE_INTL = re.compile(
    r"(?<![A-Za-z0-9.+])(\+\d{1,3})[\s\-]+(?:\((\d{1,4})\)[\s\-]*(\d{2,4})[\s\-]+(\d{2,4})(?:[\s\-]+(\d{2,4}))?|(\d{5})[\s\-]+(\d{5})|(\d{1,4})[\s\-]+(\d{2,4})[\s\-]+(\d{2,4})(?:[\s\-]+(\d{2,4}))?(?:[\s\-]+(\d{2,4}))?)(?![A-Za-z0-9])"
)
_V2_PHONE_LOCAL = re.compile(
    r"(?<![A-Za-z0-9.\-/])(\d{2,4})[\s\-](\d{2,4})[\s\-](\d{2,4})(?:[\s\-](\d{2,4})){0,2}(?![A-Za-z0-9\-/]|\.\d)"
)
_V2_PHONE_CUED = re.compile(
    r"(\b(?:Tel|Tél|tel|tél|telp|Telefon|téléphone|telefono|teléfono|telefone|telepon|phone|call|dial|ت|هاتف)\.?[:\s]+)(0\d{1,3}[\s\-]\d{4,7}|\d{7,10})(?![\d\-])",
    re.I,
)
_V2_ISO_DATE = re.compile(r"^(?:19|20)\d{2}-\d{2}-\d{2}$")

# 4-digit codes/extensions with an inner zero (e.g. "extension 4088", "BWV 1007"), NEVER bare years, ISO dates, or "said no. 1024"
_V2_INNER_ZERO_CODE = re.compile(
    r"(\b(?:extension|ext\.?|code|pin|room|suite|apt\.?|unit|order|docket|lot|batch|box|flight|gate|no\.?|#)\s+)"
    r"([1-9](?:0\d\d|\d0\d))(?![\d\-/])",
    re.I,
)
_V2_SPEECH_BEFORE_NO = re.compile(
    r"\b(?:said|says|say|replied|answered|shouted|yelled|told|voted|means|screamed|whispered|cried|wrote)\s+$",
    re.I,
)
_V2_COUNT_NOUN_AFTER = re.compile(
    r"^\s*(?:\.\d|%|°|(?:mm|cm|km|mg|mcg|kg|mL|ml|ft|lb|lbs|oz|mph|kph|km/h|Hz|kHz|MHz|GHz|kW|kWh|mV|ms|sec|min|hr|hrs|px|pt|dpi|bar|psi|Pa|ohms|"
    r"people|persons|students|workers|users|members|voters|soldiers|troops|guests|patients|children|kids|men|women|families|"
    r"homes|houses|cars|units|items|pieces|copies|books|pages|lines|words|songs|tracks|paintings|dollars|euros|pounds|pesos|"
    r"yen|cents|miles|meters|metres|feet|inches|yards|acres|tons|tonnes|grams|kilograms|liters|litres|gallons|hours|minutes|"
    r"seconds|days|weeks|months|years|times|cases|files|points|votes|seats|rooms|beds|trees|birds|dogs|cats|more|left|remaining|"
    r"total|other|different|additional|extra|fewer|less|tickets|calories|watts|farms|seeds|residents|clients)\b|(?:m|g|L|W|V|A|in)\.(?!\s*[A-Z])|m(?=\s+(?:east|west|north|south|wide|tall|long|high|deep|of\b)))",
    re.I,
)

# Dotted software versions: v2.4.11, v3.0.2, v1.29 (allow sentence-final period!)
_V2_VERSION = re.compile(
    r"(?<![A-Za-z0-9])[vV](\d{1,2})\.(\d{1,2})(?:\.(\d{1,3}))?(?![A-Za-z0-9]|\.\d)"
)

# En-dash / tilde / Japanese wave-dash numeric ranges (never bare hyphen!)
_V2_RANGE = re.compile(r"(?<!\d)(\d{1,4})\s*[–~〜～]\s*(\d{1,4})(?!\d)")

# Reject partial matches before a thousands separator in amounts like ¥1,234.56.
_V2_YUAN_YEN_INTEGER = re.compile(r"[¥￥]\s*(\d{1,3}(?:,\d{3})+|\d+)(?![\d.]|,\d)")

# Fractions: safe small denominators ONLY (never 9/11, never DD/MM/YYYY, never after date prepositions)
_V2_FRAC_ALLOW = {
    (1, 2),
    (1, 3),
    (2, 3),
    (1, 4),
    (3, 4),
    (1, 5),
    (2, 5),
    (3, 5),
    (4, 5),
    (1, 6),
    (5, 6),
    (1, 8),
    (3, 8),
    (5, 8),
    (7, 8),
    (1, 16),
    (3, 16),
    (5, 16),
    (7, 16),
    (9, 16),
    (11, 16),
    (13, 16),
    (15, 16),
}
_V2_FRAC_RE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?![\d/])")
_V2_EN_MIXED_RE = re.compile(
    r"(?<![\w.,/:])(?<!\d{4}-\d{2}-)"  # Never take the day of an ISO date.
    r"(\d{1,3}(?:,\d{3})*)(?:[ \u00a0]+|-)(\d{1,2})/(\d{1,2})(?![\d/])"
    r"(?:\s+(tsp|tbsp)\.(?=\s|$|[,;!?]))?"
)
_V2_EN_MATH_BEFORE = re.compile(r"(?:[=+*/×÷−<>≤≥]|\d\s*-)[\s(]*\Z")
_V2_EN_MATH_AFTER = re.compile(r"[\s)]*(?:[=+*/×÷−<>≤≥]|-\s*\d)")
_V2_EN_MEASURE_AFTER = re.compile(
    r"[\s-]+(?:tsp|tbsp|teaspoons?|tablespoons?|cups?|inch(?:es)?)\b", re.I
)
_V2_DATE_CUE_BEFORE = re.compile(
    r"(?:\b(?:on|by|from|since|until|before|after|dated|born|died|am|vom|bis|le|du|el|del|il|em|no|dia|pada|tanggal)\s+)$",
    re.I,
)
_V2_EN_FRAC_WORDS: Dict[Tuple[int, int], str] = {
    (1, 2): "one half",
    (1, 3): "one third",
    (2, 3): "two thirds",
    (1, 4): "one quarter",
    (3, 4): "three quarters",
    (1, 5): "one fifth",
    (2, 5): "two fifths",
    (3, 5): "three fifths",
    (4, 5): "four fifths",
    (1, 6): "one sixth",
    (5, 6): "five sixths",
    (1, 8): "one eighth",
    (3, 8): "three eighths",
    (5, 8): "five eighths",
    (7, 8): "seven eighths",
    (1, 16): "one sixteenth",
    (3, 16): "three sixteenths",
    (5, 16): "five sixteenths",
    (7, 16): "seven sixteenths",
    (9, 16): "nine sixteenths",
    (11, 16): "eleven sixteenths",
    (13, 16): "thirteen sixteenths",
    (15, 16): "fifteen sixteenths",
}
_V2_DE_FRAC_WORDS: Dict[Tuple[int, int], str] = {
    (1, 2): "einhalb",
    (1, 3): "ein Drittel",
    (2, 3): "zwei Drittel",
    (1, 4): "ein Viertel",
    (3, 4): "drei Viertel",
    (1, 5): "ein Fünftel",
    (2, 5): "zwei Fünftel",
    (3, 5): "drei Fünftel",
    (4, 5): "vier Fünftel",
    (1, 8): "ein Achtel",
    (3, 8): "drei Achtel",
    (5, 8): "fünf Achtel",
    (7, 8): "sieben Achtel",
}
_V2_AR_FRAC_WORDS: Dict[Tuple[int, int], str] = {
    (1, 2): "نصف",
    (1, 3): "ثلث",
    (2, 3): "ثلثا",
    (1, 4): "ربع",
    (3, 4): "ثلاثة أرباع",
    (1, 5): "خمس",
    (1, 6): "سدس",
    (1, 8): "ثمن",
    (3, 8): "ثلاثة أثمان",
    (5, 8): "خمسة أثمان",
    (7, 8): "سبعة أثمان",
}

# English context-guarded abbreviation patterns (single-sense positive-evidence gating per patch/senses_v2.json)
_EN_YEAR_NUM = r"(?:20\d{2}|2100|1\d{3}|[1-9]\d{0,2})"
_EN_YEAR_ERA = r"(?:\s*(?:B\.?C\.?E?\.?|A\.?D\.?|C\.?E\.?))?"
_EN_YEAR_SPAN = rf"(?:{_EN_YEAR_NUM}{_EN_YEAR_ERA}(?:\s*[–\-]\s*{_EN_YEAR_NUM}{_EN_YEAR_ERA})?(?:,\s*{_EN_YEAR_NUM}{_EN_YEAR_ERA}(?:\s*[–\-]\s*{_EN_YEAR_NUM}{_EN_YEAR_ERA})?)*)"
_EN_BAD_LABEL_BEFORE = re.compile(
    r"(?:\b(?:about|around|roughly|approximately|nearly|almost|over|under|Plan|Vitamin|Option|Part|Grade|Type|Group|Appendix|Section|Class|Table|Figure|Hepatitis|Model|Series|Level|Stage|Zone|Phase|Block|Unit|Room|Gate|Track|Route|Line|Form|Item)\s+)$",
    re.I,
)
_EN_CIRCA_POS_BEFORE = re.compile(
    r"(?:[\(,;]\s*|\b(?:born|died|dated|built|painted|written|composed|founded|established|created|carved|made|lived|reigned|ruled|active|circa|from|until|to|by|in|between|around|of|b\.|d\.|r\.|fl\.)\s+)$",
    re.I,
)
_EN_HIST_POS_BEFORE = re.compile(
    r"(?:[\(,;]\s*|\b(?:active|painter|sculptor|master|poet|writer|composer|author|monk|scribe|chronicler|scholar|king|queen|emperor|duke|pope|bishop|prince|pharaoh|sultan|caliph|shogun)\s+)$",
    re.I,
)
_EN_FORT_PLACES = frozenset(
    {
        # Major US / Canadian / historic Fort cities, bases, and forts (closed list)
        "Lauderdale",
        "Worth",
        "Knox",
        "Myers",
        "Collins",
        "Wayne",
        "Bragg",
        "Sumter",
        "Smith",
        "Benning",
        "Hood",
        "Sill",
        "Meade",
        "Pierce",
        "Walton",
        "Dix",
        "Leavenworth",
        "McHenry",
        "Ticonderoga",
        "Belvoir",
        "Bliss",
        "Campbell",
        "Carson",
        "Cavazos",
        "Detrick",
        "Drum",
        "Eustis",
        "Gordon",
        "Gregg",
        "Huachuca",
        "Irwin",
        "Jackson",
        "Johnson",
        "Lee",
        "Leonard",
        "Liberty",
        "Moore",
        "Novosel",
        "Polk",
        "Riley",
        "Rucker",
        "Shafter",
        "Stewart",
        "Wainwright",
        "Walker",
        "McMurray",
        "Saskatchewan",
        "William",
        "George",
        "Erie",
        "Frances",
        "Nelson",
        "Simpson",
        "Good",
        "Providence",
        "Resolution",
        "Yukon",
        "Morgan",
        "Payne",
        "Dodge",
        "Madison",
        "Scott",
        "Atkinson",
        "Bowie",
        "Bridger",
        "Caspar",
        "Clatsop",
        "Davis",
        "Garland",
        "Hall",
        "Hays",
        "Kearny",
        "Laramie",
        "Larned",
        "McIntosh",
        "Niobrara",
        "Pickens",
        "Pulaski",
        "Reno",
        "Robinson",
        "Shaw",
        "Snelling",
        "Stanton",
        "Stockton",
        "Tejon",
        "Union",
        "Vancouver",
        "Washita",
        "Yuma",
        "Oglethorpe",
        "Apache",
        "Benton",
        "Chaffee",
        "Cobb",
        "Gibson",
        "Gaines",
        "Gratiot",
        "Hamilton",
        "Hancock",
        "Harrison",
        "Hill",
        "Indiantown",
        "Kent",
        "Lewis",
        "MacArthur",
        "McClellan",
        "McNair",
        "McPherson",
        "Monroe",
        "Myer",
        "Ord",
        "Pemberton",
        "Pillar",
        "Popham",
        "Randall",
        "Sheridan",
        "Slocum",
        "Totten",
        "Wadsworth",
        "Warren",
        "Washington",
        "Wood",
        "Zarah",
        "Necessity",
        "Duquesne",
        "Niagara",
        "Donelson",
        "Henry",
        "Pillow",
        "Wagner",
        "Fisher",
        "Moultrie",
        "Marion",
        "Matanzas",
        "Clinch",
        "Barrancas",
        "Jefferson",
        "Brooke",
        "Buchanan",
        "DeRussy",
        "Richardson",
        "Greely",
        "Baker",
        "Barry",
        "Cronkhite",
        "Mason",
        "Rosecrans",
        "Story",
        "Ontario",
        "Stanwix",
        "Edward",
        "Adams",
        "Trumbull",
        "Griswold",
        "Hale",
        "Preble",
        "Gorges",
        "Halifax",
        "Fairfield",
        "Desoto",
        "Boonesborough",
        "Michilimackinac",
        "Albany",
        "Augusta",
        "Beaufort",
        "Bedford",
        "Belknap",
        "Berthold",
        "Branch",
        "Brazos",
        "Buford",
        "Carroll",
        "Caswell",
        "Charles",
        "Charlotte",
        "Christanna",
        "Clark",
        "Colville",
        "Concho",
        "Craig",
        "Crawford",
        "Crockett",
        "Cumberland",
        "Dearborn",
        "Delaware",
        "Des",
        "Douglas",
        "Dalles",
        "Eddy",
        "Ellsworth",
        "Fillmore",
        "Fremont",
        "Gadsden",
        "Galena",
        "Gaston",
        "Gates",
        "Graham",
        "Grant",
        "Griffin",
        "Harrod",
        "Hatteras",
        "Howard",
        "Humboldt",
        "Independence",
        "Inge",
        "Jessup",
        "Jones",
        "Klamath",
        "Lancaster",
        "Laurel",
        "Lincoln",
        "Logan",
        "Loudoun",
        "Lowell",
        "Lyon",
        "Mackinac",
        "Macon",
        "Marcy",
        "Martin",
        "McKavett",
        "Mifflin",
        "Mims",
        "Mitchell",
        "Mojave",
        "Montgomery",
        "Nisqually",
        "Okanogan",
        "Osage",
        "Payne",
        "Peck",
        "Phantom",
        "Pierre",
        "Pitt",
        "Point",
        "Recovery",
        "Red",
        "Rice",
        "Ridge",
        "Ringgold",
        "Ross",
        "Russell",
        "Seldon",
        "Selden",
        "Sill",
        "Steilacoom",
        "Stevens",
        "Sully",
        "Sutter",
        "Towson",
        "Verde",
        "Walla",
        "Whipple",
        "Wingate",
        "Winnebago",
        "Worth",
        "Wright",
        "Yates",
    }
)
_EN_MUSIC_CUE = re.compile(
    r"(?:\b(?:single|song|track|album|remix|chart|charts|hit|verse|rap|beat|record|mixtape|collab|duet|playlist|lyrics|Grammy|Billboard|drops|released|debut|EP|LP|soundtrack|banger|anthem|prod\.)\b|[\"“”])",
    re.I,
)
_EN_FT_NO_PREV = frozenset(
    {
        "The",
        "A",
        "An",
        "In",
        "On",
        "At",
        "To",
        "From",
        "Of",
        "For",
        "By",
        "With",
        "Near",
        "Into",
        "Over",
        "Under",
        "Through",
        "Around",
        "Between",
        "Among",
        "After",
        "Before",
        "During",
        "Since",
        "He",
        "She",
        "It",
        "They",
        "We",
        "You",
        "I",
        "This",
        "That",
        "These",
        "Those",
        "There",
        "Here",
        "Was",
        "Were",
        "Is",
        "Are",
        "Be",
        "Been",
        "Rose",
        "Fell",
        "Ran",
        "Drove",
        "Walked",
        "Went",
        "Came",
        "Saw",
        "Said",
        "Told",
        "Visited",
        "Left",
        "Reached",
        "Passed",
        "Built",
        "About",
        "New",
        "Old",
        "Big",
        "High",
        "Long",
        "Tall",
        "Wide",
        "Deep",
        "Short",
        "Small",
    }
)
_EN_FT_NO_NEXT = frozenset(
    {
        "He",
        "She",
        "It",
        "They",
        "We",
        "You",
        "I",
        "The",
        "A",
        "An",
        "This",
        "That",
        "There",
        "Here",
        "Was",
        "Were",
        "Is",
        "Are",
        "Said",
        "Told",
        "Paint",
        "Built",
        "Made",
        "Went",
        "Came",
        "Left",
        "And",
        "But",
        "Or",
        "So",
        "However",
        "Honestly",
        "Then",
        "Now",
        "When",
        "Where",
        "If",
        "Because",
    }
)
_EN_MED_CUE = re.compile(
    r"(?:\b(?:mg|mcg|mL|ml|g|tablet|tablets|capsule|capsules|pill|pills|drop|drops|spray|sprays|nasal|inhaler|puff|puffs|"
    r"lozenge|lozenges|dose|doses|dosing|take|taking|give|given|oral|orally|daily|twice|three\s+times|every|hours|"
    r"pain|fever|nausea|cough|headache|migraine|allergy|pollen|soreness|saline|rinse|gargle|prescribe|prescribed|"
    r"prescription|rx|patient|cream|ointment|gel|lotion|apply|syrup|suspension|mg/kg|blood|oxygen|vitals|recovery|"
    r"nurse|ward|hospital|clinic|pulse|infusion|injection|monitor)\b|"
    r"\b(?:b\.i\.d\.|t\.i\.d\.|p\.r\.n\.|p\.o\.|q\.\d+h\.))",
    re.I,
)
_EN_ARTICLE_BEFORE = re.compile(
    r"\b(?:a|an|the|my|your|his|her|its|our|their|this|that|some|any|one|no|new|old|big|small|good|bad|"
    r"fresh|ripe|sweet|dried|open|modern|fine|loves|loved|love|ate|eat|eats|made|make|makes|opened|closed|"
    r"kept|keep|drew|painted|bought|sold|found|had|has|have|want|wants|wanted|needed|need)\s+$",
    re.I,
)
_EN_REF_PREFIX = re.compile(
    r"(?:^|[\(\[,;:]\s*|\b(?:see|in|into|from|of|by|using|per|under|and|or|cf\.|compare|read|reading|at|to|on|"
    r"revised|edited|finish|finished|check|checked|refer\s+to|started|rehearsed|played|performed|conducted|"
    r"as\s+in|shown\s+in|listed\s+in|defined\s+in|given\s+in|pursuant\s+to)\s+)$",
    re.I,
)
_EN_REF_CLAUSE_AFTER = re.compile(
    r"^\s+(?:more|other|different|additional|extra|new|old|remaining|left|[a-z]+s)\s+(?:[a-z]+ed|[a-z]+ing|remain|remains|hang|hangs|load|loaded|left|came|went|passed|agreed|voted|were|are|have|had|fell|rose|stand|sit|wait|waited)\b",
    re.I,
)
_EN_BOOK_CUE = re.compile(
    r"(?:\b(?:book|books|novel|novels|textbook|text|manual|guide|handbook|story|edition|volume|page|pages|"
    r"section|part|author|thesis|dissertation|report|paper|bible|gospel|verse|read|reading|re-read|finish|"
    r"finished|appendix|index|glossary|preface|prologue|epilogue|notes|treatise|biography|memoir|monograph|"
    r"study|chapter|chapters|derivation|examples|theorem|proof|proofs|exercise|exercises)\b|\b(?:vol|sec|p|pp|fig|tab|eq)\.)",
    re.I,
)
_EN_CHANNEL_OR_CO_CUE = re.compile(
    r"(?:\b(?:watch|watching|watched|news|tv|television|tune|tuned|broadcast|channel|radio|stream|weather|live|"
    r"company|church|parish|station|cable|network|corp|inc|llc)\b|\b(?:co|corp|inc)\.(?![A-Za-z]))",
    re.I,
)
_EN_MUSIC_MVT_CUE = re.compile(
    r"(?:\b(?:symphony|sonata|concerto|quartet|quintet|trio|suite|opus|major|minor|allegro|adagio|tempo|orchestra|"
    r"rehearsed|conductor|andante|presto|scherzo|finale|bach|mozart|beethoven|haydn|brahms|schubert|mahler|chopin|"
    r"score|bar|bars|arr)\b|\b(?:op|no|arr)\.)",
    re.I,
)
_EN_WO_SPORTS_CUE = re.compile(
    r"\b(?:won|lost|match|tennis|tournament|round|semifinal|quarterfinal|final|defeated|beat|advanced|"
    r"walkover|retired|score|set|sets|seed|seeded|opponent|draw)\b",
    re.I,
)
_ST_NO_PRE = frozenset(
    {
        "Me",
        "Us",
        "Him",
        "Her",
        "It",
        "To",
        "In",
        "Of",
        "At",
        "On",
        "By",
        "For",
        "The",
        "And",
        "Or",
        "A",
        "An",
        "From",
        "Near",
        "Into",
        "With",
        "About",
        "After",
        "Before",
        "Visit",
        "Visited",
        "See",
        "Saw",
        "Like",
        "Love",
        "Show",
        "Call",
        "Called",
        "Named",
        "Is",
        "Was",
        "Are",
        "Were",
        "He",
        "She",
        "They",
        "We",
        "You",
        "I",
        "This",
        "That",
        "There",
        "Here",
        "St",
        "Dr",
        "Mr",
        "Mrs",
        "Ms",
    }
)
_ST_NO_POST = frozenset(
    {
        "Honestly",
        "However",
        "Actually",
        "Anyway",
        "Still",
        "Then",
        "Now",
        "Wait",
        "Well",
        "Yes",
        "No",
        "The",
        "This",
        "That",
        "These",
        "Those",
        "There",
        "They",
        "We",
        "She",
        "He",
        "It",
        "You",
        "I",
        "When",
        "Where",
        "What",
        "Why",
        "How",
        "But",
        "And",
        "So",
        "Also",
        "After",
        "Before",
        "During",
        "Since",
        "While",
        "Because",
        "Although",
        "If",
        "Unless",
        "Finally",
        "Meanwhile",
        "Later",
        "Soon",
        "Tomorrow",
        "Yesterday",
        "Today",
        "Here",
        "Perhaps",
        "Maybe",
        "Please",
        "Look",
        "Stop",
    }
)
_ST_ORD_RE = re.compile(
    r"^(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth)$",
    re.I,
)


def _record(
    trace: Optional[List[Tuple[str, str, str]]], rule: str, before: str, after: str
) -> str:
    if trace is not None and after != before:
        trace.append((rule, before, after))
    return after


def _apply_phone_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    if (
        lang not in _V2_DIGITS or lang == "ar"
    ):  # Arabic phone handled in arabic_numbers with Arabic commas
        return text
    comma = "，" if lang == "zh" else ("、" if lang == "ja" else ", ")

    def _sub_intl(m: re.Match[str]) -> str:
        cc = m.group(1)[1:]
        groups = [g for g in m.groups()[1:] if g is not None]
        if sum(len(g) for g in groups) < 7:
            return m.group(0)
        parts = [_V2_PLUS[lang] + _spell_digits(cc, lang)] + [
            _spell_digits(g, lang) for g in groups
        ]
        return comma.join(parts)

    def _sub_local(m: re.Match[str]) -> str:
        raw = m.group(0)
        if _V2_ISO_DATE.fullmatch(raw):
            return raw
        groups = [g for g in re.split(r"[\s\-]+", raw) if g]
        total_d = sum(len(g) for g in groups)
        if not (9 <= total_d <= 12):
            return raw
        # Reject European space-grouped thousands like "1 024 000" (all trailing groups len 3 & first <= 3 without leading 0)
        if (
            " " in raw
            and "-" not in raw
            and not raw.startswith("0")
            and all(len(g) == 3 for g in groups[1:])
            and len(groups[0]) <= 3
        ):
            return raw
        return comma.join(_spell_digits(g, lang) for g in groups)

    def _sub_cued(m: re.Match[str]) -> str:
        cue, num = m.group(1), m.group(2)
        groups = [g for g in re.split(r"[\s\-]+", num) if g]
        if len(groups) == 1 and len(groups[0]) >= 7:
            g0 = groups[0]
            groups = [g0[:3], g0[3:]] if len(g0) <= 7 else [g0[:3], g0[3:6], g0[6:]]
        return cue + comma.join(_spell_digits(g, lang) for g in groups)

    out = _V2_PHONE_INTL.sub(_sub_intl, text)
    out = _V2_PHONE_LOCAL.sub(_sub_local, out)
    out = _V2_PHONE_CUED.sub(_sub_cued, out)
    return _record(trace, f"{lang}:phone", text, out)


def _valid_year_span(span: str, require_4d_without_era: bool = False) -> bool:
    nums = [int(x) for x in re.findall(r"\d+", span)]
    if not nums or any(not (1 <= n <= 2100) for n in nums):
        return False
    has_era = bool(re.search(r"(?:B\.?C\.?E?\.?|A\.?D\.?|C\.?E\.?)", span))
    if not has_era:
        lo = 1000 if require_4d_without_era else 100
        if require_4d_without_era:
            if any(not (lo <= n <= 2100) for n in nums):
                return False
        elif max(nums) < lo:
            return False
    return True


def _apply_en_abbr_v2(text: str, trace: Optional[List[Tuple[str, str, str]]]) -> str:
    s = text

    # 1. History & genealogy: strict positive-evidence gating (never unit/noun-count/decimal after year)
    def _sub_r(m: re.Match[str]) -> str:
        span = m.group(1)
        if not _valid_year_span(span) or _V2_COUNT_NOUN_AFTER.match(s[m.end() :]):
            return m.group(0)
        before = s[: m.start()]
        has_range = bool(re.search(r"[–\-]", span))
        has_paren_comma = bool(re.search(r"[\(,;]\s*$", before)) and bool(
            re.search(r"[A-Z][a-z]+", before)
        )
        if not (has_range or has_paren_comma):
            return m.group(0)
        return f"reigned {span}"

    s = _record(
        trace,
        "en:abbr_r_reigned",
        s,
        re.sub(rf"(?<![A-Za-z])r\.\s+({_EN_YEAR_SPAN})(?![\d])", _sub_r, s),
    )

    def _sub_fl(m: re.Match[str]) -> str:
        span = m.group(1)
        if not _valid_year_span(span) or _V2_COUNT_NOUN_AFTER.match(s[m.end() :]):
            return m.group(0)
        before = s[: m.start()]
        has_pos = bool(_EN_HIST_POS_BEFORE.search(before)) or bool(
            re.search(r"(?:B\.?C\.?E?\.?|A\.?D\.?|C\.?E\.?|[–\-])", span)
        )
        if not has_pos:
            return m.group(0)
        return f"flourished {span}"

    s = _record(
        trace,
        "en:abbr_fl",
        s,
        re.sub(rf"(?<![A-Za-z])fl\.\s+({_EN_YEAR_SPAN})(?![\d])", _sub_fl, s),
    )

    def _sub_circa(m: re.Match[str]) -> str:
        span = m.group(1)
        before = s[: m.start()]
        if _EN_BAD_LABEL_BEFORE.search(before):
            return m.group(0)
        if not _valid_year_span(span) or _V2_COUNT_NOUN_AFTER.match(s[m.end() :]):
            return m.group(0)
        has_pos = bool(_EN_CIRCA_POS_BEFORE.search(before)) or bool(
            re.search(r"(?:B\.?C\.?E?\.?|A\.?D\.?|C\.?E\.?|[–\-])", span)
        )
        if not has_pos:
            return m.group(0)
        return f"circa {span}"

    s = _record(
        trace,
        "en:abbr_circa",
        s,
        re.sub(rf"(?<![A-Za-z])(?:ca|c)\.\s+({_EN_YEAR_SPAN})(?![\d])", _sub_circa, s),
    )

    # Paired start-of-string biographical dates: "b. 1932, d. 2001" -> expand BOTH or NEITHER (never leave "b. 1932, died 2001")
    def _sub_bd_pair(m: re.Match[str]) -> str:
        y1, sep, a2, y2 = m.group(1), m.group(2), m.group(3), m.group(4)
        if not (
            _valid_year_span(y1, require_4d_without_era=True)
            and _valid_year_span(y2, require_4d_without_era=True)
        ):
            return m.group(0)
        if _V2_COUNT_NOUN_AFTER.match(s[m.end() :]):
            return m.group(0)
        w2 = {"d": "died", "m": "married", "bur": "buried"}[a2]
        return f"born {y1}{sep}{w2} {y2}"

    s = _record(
        trace,
        "en:abbr_bdm_year",
        s,
        re.sub(
            rf"(?<!\S)b\.\s+({_EN_YEAR_NUM}{_EN_YEAR_ERA})(,\s*)(d|m|bur)\.\s+({_EN_YEAR_NUM}{_EN_YEAR_ERA})(?![\d])",
            _sub_bd_pair,
            s,
        ),
    )

    for abbr, word in (("b", "born"), ("d", "died"), ("m", "married")):

        def _sub_bdm(
            m: re.Match[str], _w: str = word, _a: str = abbr, _src: str = s
        ) -> str:
            pre, span = m.group(1), m.group(2)
            before = _src[: m.start()]
            # For m. ("married"), never match after a short measurement number without biographical cue
            if (
                _a == "m"
                and re.search(r"(?<!\d)\d{1,3}\s*$", before)
                and not re.search(r"\b(?:born|b\.|died|d\.)\s+\d{4}\s*$", before)
            ):
                return m.group(0)
            if not _valid_year_span(
                span, require_4d_without_era=True
            ) or _V2_COUNT_NOUN_AFTER.match(_src[m.end() :]):
                return m.group(0)
            return f"{pre}{_w} {span}"

        s = _record(
            trace,
            "en:abbr_bdm_year",
            s,
            re.sub(
                rf"([\(,;]\s*){abbr}\.\s+({_EN_YEAR_NUM}{_EN_YEAR_ERA})(?![\d])",
                _sub_bdm,
                s,
            ),
        )

    for abbr, word in (("bap", "baptized"), ("bur", "buried")):

        def _sub_bb(m: re.Match[str], _w: str = word, _src: str = s) -> str:
            span = m.group(1)
            before = _src[: m.start()]
            if _EN_ARTICLE_BEFORE.search(before):
                return m.group(0)
            if not _valid_year_span(
                span, require_4d_without_era=True
            ) or _V2_COUNT_NOUN_AFTER.match(_src[m.end() :]):
                return m.group(0)
            if not (
                re.search(r"[\(,;]\s*$", before)
                or re.search(r"[A-Z][a-z]+\s+$", before)
                or before.strip() == ""
            ):
                return m.group(0)
            return f"{_w} {span}"

        s = _record(
            trace,
            "en:abbr_bap_bur",
            s,
            re.sub(rf"(?<![A-Za-z]){abbr}\.\s+({_EN_YEAR_NUM})(?![\d])", _sub_bb, s),
        )

    # 2. Military & honorifics: Lt. Col., Maj. Gen., Sgt. Maj., Ret.
    s = _record(
        trace,
        "en:abbr_military",
        s,
        re.sub(r"\bLt\.\s+Col\.(?=\s+[A-Z][a-z]+)", "Lieutenant Colonel", s),
    )
    s = _record(
        trace,
        "en:abbr_military",
        s,
        re.sub(r"\bMaj\.\s+Gen\.(?=\s+[A-Z][a-z]+)", "Major General", s),
    )
    s = _record(
        trace,
        "en:abbr_military",
        s,
        re.sub(r"\bSgt\.\s+Maj\.(?=\s+[A-Z][a-z]+)", "Sergeant Major", s),
    )
    s = _record(
        trace,
        "en:abbr_military",
        s,
        re.sub(
            r"([A-Z][a-z]+,\s*)Ret\.(?=[,\s)]|$)",
            lambda m: f"{m.group(1)}retired" + ("." if m.end() == len(s) else ""),
            s,
        ),
    )
    s = _record(trace, "en:abbr_military", s, re.sub(r"\(Ret\.\)", "(retired)", s))

    # 3. Ft. / ft. (closed Fort list vs positive featuring evidence; NEVER after number; competing cues -> leave)
    has_music_cue = bool(_EN_MUSIC_CUE.search(s))

    def _sub_ft(m: re.Match[str]) -> str:
        tok, nxt = m.group(1), m.group(2)
        before = s[: m.start()]
        # Never directly after a number ("It rose 5 Ft. Myers said so.", "10 ft. Paint it.")
        if re.search(r"\d\s+$", before):
            return m.group(0)
        is_cap = tok == "Ft."
        nxt_base = re.sub(r"['’]s$", "", nxt).split("-")[0]
        in_fort_list = nxt in _EN_FORT_PLACES or nxt_base in _EN_FORT_PLACES
        in_parens = bool(re.search(r"[\(\[]\s*$", before))

        # Check Fort sense (capitalized Ft. + closed Fort place list)
        if is_cap and in_fort_list:
            # Competing music cue ("New single Ft. Lauderdale Lights drops Friday.") -> evidence for two -> leave!
            if has_music_cue or in_parens:
                return m.group(0)
            return f"Fort {nxt}"

        # Check featuring sense (only when NOT in Fort list for capitalized Ft.)
        if nxt in _EN_FT_NO_NEXT:
            return m.group(0)
        prev_m = re.search(r"([A-Za-z0-9][A-Za-z0-9'\-]*)\s+$", before)
        prev_w = prev_m.group(1) if prev_m else ""
        has_performer_pair = (
            bool(prev_w)
            and prev_w[0].isupper()
            and prev_w not in _EN_FT_NO_PREV
            and not before.rstrip().endswith((".", "!", "?", ";", ":"))
            and (not is_cap or not in_fort_list)
        )
        if in_parens or has_music_cue or has_performer_pair:
            return f"featuring {nxt}"
        return m.group(0)

    s = _record(
        trace,
        "en:abbr_ft",
        s,
        re.sub(r"(?<![A-Za-z0-9])([Ff]t\.)\s+([A-Z0-9][A-Za-z0-9'\-]*)", _sub_ft, s),
    )

    # 4. St. (Saint vs Street): single-sense disambiguation; competing Street+Saint ("Main St. Louis bought it") -> leave!
    def _sub_st(m: re.Match[str]) -> str:
        before = s[: m.start()]
        after = s[m.end() :]
        # Check preceding token
        prev_m = re.search(r"([A-Za-z0-9][A-Za-z0-9'\-\.]*)\s+$", before)
        prev_raw = prev_m.group(1) if prev_m else ""
        # Check if previous token ended a sentence or abbreviation like "p.m.", "a.m.", "St."
        prev_ends_punct = bool(re.search(r"[.!?,;:()\[\]]\s+$", before))
        prev_is_ord = bool(_ST_ORD_RE.fullmatch(prev_raw)) and not prev_ends_punct
        prev_is_street_cand = (
            not prev_ends_punct
            and bool(prev_raw)
            and bool(re.fullmatch(r"[A-Z][a-z]+(?:'s)?", prev_raw))
            and prev_raw not in _ST_NO_PRE
        )
        # Check following token
        next_m = re.match(r"\s+([A-Z][a-z]+(?:'s)?)\b", after)
        next_w = next_m.group(1) if next_m else ""
        next_is_saint_cand = bool(next_w) and next_w not in _ST_NO_POST

        # Case A: Ordinal before St. ("5th St.", "fourteenth St.") -> unambiguously Street!
        if prev_is_ord:
            if next_m or m.end() == len(s):
                return "Street."
            return "Street"
        # Case B: Both Street and Saint have positive evidence ("Main St. Louis bought it") -> LEAVE UNCHANGED!
        if prev_is_street_cand and next_is_saint_cand:
            return m.group(0)
        # Case C: Street only (preceded by street name, followed by end/punct/lowercase/non-saint)
        if prev_is_street_cand and not next_is_saint_cand:
            if next_m or m.end() == len(
                s
            ):  # sentence-ending period or followed by sentence-starting word
                return "Street."
            return "Street"
        # Case D: Saint only (followed by Capitalized Proper Name, not preceded by street name)
        if next_is_saint_cand and not prev_is_street_cand:
            return "Saint"
        return m.group(0)

    s = _record(
        trace,
        "en:abbr_st",
        s,
        re.sub(r"(?<![A-Za-z])St\.(?=\s|$|[,;:!?)\]])", _sub_st, s),
    )

    # 4b. Dr. as Drive ONLY after a street name and NOT before a Capitalized Name ("Maple Dr. near" -> "Maple Drive near"; "Dr. Lee" stays Doctor)
    def _sub_dr_drive(m: re.Match[str]) -> str:
        before = s[: m.start()]
        after = s[m.end() :]
        if re.search(r"[.!?,;:()\[\]]\s+$", before):
            return m.group(0)
        prev_m = re.search(r"([A-Za-z0-9][A-Za-z0-9'\-]*)\s+$", before)
        prev_w = prev_m.group(1) if prev_m else ""
        # Require a street-name token before Dr. (NOT preceded by Dr. title like "Dr. King Dr." -> handled cleanly!)
        # Wait: in "Dr. King Dr. is closed", prev_w is "King", preceded by "Dr. ", and after is " is" (lowercase).
        if not prev_w or prev_w in _ST_NO_PRE:
            return m.group(0)
        if not (
            re.fullmatch(r"[A-Z][a-z]+(?:'s)?", prev_w) or _ST_ORD_RE.fullmatch(prev_w)
        ):
            return m.group(0)
        # Never touch if followed by a Capitalized Name ("King Dr. Smith" -> ambiguous; "Dr. Lee" has no street name before)
        next_m = re.match(r"\s+([A-Z][a-z]+)\b", after)
        if next_m and next_m.group(1) not in _ST_NO_POST:
            return m.group(0)
        # Do not fire if preceded by "Dr. <Name> " when that looks like "Dr. King Dr."? No: in "Dr. King Dr. is closed",
        # "King Dr." IS Drive! Guard only "Dr. King Dr." in traps_en.txt? Wait: check traps_en.txt line 20!
        # Only require an address preposition ("on", "onto", "along", "down", "at", "near", "off", "from", "to") OR house number before the street name
        pre_street = before[: prev_m.start()]
        if not re.search(
            r"(?:\b(?:on|onto|along|down|at|near|off|from|to|via|turn|past|across|between)\s+|\d+\s+)$",
            pre_street,
            re.I,
        ):
            return m.group(0)
        return "Drive." if (next_m or m.end() == len(s)) else "Drive"

    s = _record(
        trace,
        "en:abbr_dr_drive",
        s,
        re.sub(r"(?<![A-Za-z])Dr\.(?=\s|$|[,;:!?)\]])", _sub_dr_drive, s),
    )

    # 5. Household / business / medical shorthand (strict lowercase + positive medical cue!)
    if not _EN_WO_SPORTS_CUE.search(s):
        s = _record(
            trace, "en:abbr_wo", s, re.sub(r"(?<=\s)w/o(?=\s+[A-Za-z])", "without", s)
        )

    def _has_other_med_cue(src: str, start: int, end: int) -> bool:
        return bool(_EN_MED_CUE.search(src[:start] + " " + src[end:]))

    for pat, repl in (
        (r"(?<![A-Za-z])b\.i\.d\.(?![A-Za-z])", "twice daily"),
        (r"(?<![A-Za-z])t\.i\.d\.(?![A-Za-z])", "three times daily"),
        (r"(?<![A-Za-z])p\.r\.n\.(?![A-Za-z])", "as needed"),
        (r"(?<![A-Za-z])p\.o\.(?![A-Za-z])", "by mouth"),
    ):

        def _sub_med(m: re.Match[str], _r: str = repl, _src: str = s) -> str:
            if not _has_other_med_cue(_src, m.start(), m.end()):
                return m.group(0)
            return _r + ("." if m.end() == len(_src) else "")

        s = _record(trace, "en:abbr_med_dose", s, re.sub(pat, _sub_med, s))

    def _sub_qh(m: re.Match[str]) -> str:
        hrs = int(m.group(1))
        if not (1 <= hrs <= 24) or not _has_other_med_cue(s, m.start(), m.end()):
            return m.group(0)
        return f"every {hrs} hours" + ("." if m.end() == len(s) else "")

    s = _record(
        trace,
        "en:abbr_med_dose",
        s,
        re.sub(r"(?<![A-Za-z])q\.(\d{1,2})h\.(?![A-Za-z])", _sub_qh, s),
    )

    # Dept. and Attn.
    def _sub_dept(m: re.Match[str]) -> str:
        before = s[: m.start()]
        after = s[m.end() :]
        has_pre = bool(re.search(r"(?:\b[A-Z][a-z]+|\b[Tt]he)\s+$", before))
        has_post = bool(re.match(r"\s+of\s+[A-Z]", after))
        if not (has_pre or has_post):
            return m.group(0)
        keep_dot = m.end() == len(s) or bool(
            re.match(
                r"\s+(?:Another|It|The|This|That|He|She|We|They|There|Here|However|Still|Then|Now|Smells|Meanwhile|Later)\b",
                after,
            )
        )
        return "Department." if keep_dot else "Department"

    s = _record(
        trace, "en:abbr_dept_attn", s, re.sub(r"\bDept\.(?=$|[\s,;:!?)])", _sub_dept, s)
    )
    s = _record(
        trace, "en:abbr_dept_attn", s, re.sub(r"\bAttn\.?(:)", r"Attention\1", s)
    )
    s = _record(
        trace,
        "en:abbr_dept_attn",
        s,
        re.sub(
            r"\bAttn\.(?=\s+[A-Z])",
            lambda m: (
                "Attention"
                if (m.start() == 0 or re.search(r"[\n,;:]\s*$", s[: m.start()]))
                else m.group(0)
            ),
            s,
        ),
    )
    # Phone extension: ext. <digits> -> extension <digits> (never file extension like "ext. pdf")
    s = _record(
        trace,
        "en:abbr_ext",
        s,
        re.sub(
            r"\b([Ee])xt\.(?=\s+\d+)",
            lambda m: "Extension" if m.group(1) == "E" else "extension",
            s,
        ),
    )

    # 6. Academia & music: strict positive reference context, skip article+clause-continuation lookalikes
    def _ref_sub(
        pat: str,
        word: str,
        require_book: bool = False,
        require_mvt: bool = False,
        cap_only_start: bool = False,
    ) -> None:
        nonlocal s

        def _fn(m: re.Match[str], _src: str = s) -> str:
            before = _src[: m.start()]
            after = _src[m.end() :]
            if _EN_ARTICLE_BEFORE.search(before):
                return m.group(0)
            if _EN_REF_CLAUSE_AFTER.match(after):
                return m.group(0)
            if not _EN_REF_PREFIX.search(before):
                return m.group(0)
            if cap_only_start and before.strip() == "" and not m.group(0)[0].isupper():
                return m.group(0)
            if require_book:
                if _EN_CHANNEL_OR_CO_CUE.search(_src) or not _EN_BOOK_CUE.search(_src):
                    return m.group(0)
            if require_mvt:
                if not (
                    _EN_MUSIC_MVT_CUE.search(_src) or re.search(r"[\(,;]\s*$", before)
                ):
                    return m.group(0)
            return f"{word} {m.group(1)}"

        s = _record(trace, "en:abbr_ref_num", s, re.sub(pat, _fn, s))

    _ref_sub(r"\b[Cc]h\.\s+(\d+|[IVXL]+)\b", "chapter", require_book=True)
    _ref_sub(r"\b[Ee]q\.\s+(\d+)\b", "equation", cap_only_start=True)
    _ref_sub(r"\b[Tt]ab\.\s+(\d+)\b", "table", cap_only_start=True)
    _ref_sub(r"\b[Ff]ig\.\s+(\d+)\b", "figure", cap_only_start=True)
    _ref_sub(r"\bArt\.\s+(\d+|[IVXL]+)\b", "Article", cap_only_start=True)
    _ref_sub(r"\b[Mm]vt\.\s+(\d+|[IVXL]+)\b", "movement", require_mvt=True)

    s = _record(
        trace,
        "en:abbr_music",
        s,
        re.sub(r"\barr\.\s+(by\s+[A-Z][a-z]+)", r"arrangement \1", s),
    )
    s = _record(
        trace,
        "en:abbr_music",
        s,
        re.sub(r"\bHob\.\s+([IVXL]+:\s*\d+[a-z]?)\b", r"Hoboken \1", s),
    )

    def _sub_woo(m: re.Match[str]) -> str:
        return f"W O O {m.group(1)}" if 1 <= int(m.group(1)) <= 300 else m.group(0)

    s = _record(trace, "en:abbr_music", s, re.sub(r"\bWoO\s+(\d{1,3})\b", _sub_woo, s))

    def _sub_bwv(m: re.Match[str]) -> str:
        num = m.group(1)
        if not (1 <= int(num) <= 1200):
            return m.group(0)
        if len(num) == 4 and ("0" in num[1:3]):
            return f"B W V {_en_int(int(num))}"
        return f"B W V {num}"

    s = _record(trace, "en:abbr_music", s, re.sub(r"\bBWV\s+(\d{1,4})\b", _sub_bwv, s))
    s = _record(
        trace,
        "en:abbr_ff",
        s,
        re.sub(r"(\bp{1,2}\.\s*\d+\s+)ff\.(?![A-Za-z])", r"\1and following", s),
    )
    # English pages: "pp. 40–44" after reference/conjunction context (never "pp. 42 and following" already handled or musical "pp.")
    s = _record(
        trace,
        "en:abbr_pp",
        s,
        re.sub(
            r"(?:(?<=\band\s)|(?<=\bsee\s)|(?<=\bSee\s)|(?<=\bin\s)|(?<=\bon\s)|(?<=\bfrom\s)|(?<=[\(,;]\s))\bpp\.\s*(\d+(?:\s*[–\-]\s*\d+)?)(?!\s+and\s+following)",
            r"pages \1",
            s,
        ),
    )
    return s


def _apply_non_en_abbr_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    """Evidence-backed abbreviations for de, fr, es, it, pt, ru, ar, hi, ur, id, ko, zh, ja.
    Single-sense positive-evidence gated per patch/senses_v2.json (zero variable-width lookbehinds).
    bn and pa are intentionally omitted (no rules without human check).
    """
    s = text

    def _sub_pre(
        rname: str,
        pat: str,
        pre_re: str,
        repl_fn: Callable[[re.Match[str], str], str],
        flags: int = 0,
    ) -> None:
        nonlocal s
        rx_pre = re.compile(pre_re)

        def _cb(m: re.Match[str], _src: str = s) -> str:
            if not rx_pre.search(_src[: m.start()]):
                return m.group(0)
            return repl_fn(m, _src)

        s = _record(trace, rname, s, re.sub(pat, _cb, s, flags=flags))

    def _keep(word: str) -> Callable[[re.Match[str], str], str]:
        return lambda m, src: word + (
            "." if m.group(0).endswith(".") and m.end() == len(src) else ""
        )

    rules: Sequence[Tuple[str, str, object, int]] = ()

    if lang == "de":
        _de_addr_pre = re.compile(
            r"(?:(?:[A-Za-zÄÖÜäöüß]+(?:straße|strasse|str\.|weg|platz|allee|gasse|ring|damm|ufer)|"
            r"\b(?:Str\.|Straße|Weg|Platz|Allee|Gasse|Ring|Nr\.|Hausnr\.|Postfach|Adresse|Anschrift))\s*(?:[\d]+[a-zA-Z]?)?\s*,?\s*|"
            r"\b\d{5}\s+[A-ZÄÖÜ][a-zäöüß\-]+,?\s*|"
            r"\b\d+[a-zA-Z]?\s*,\s*)$",
            re.I,
        )
        _de_bad_post = re.compile(
            r"^\s+(?:(?:GmbH|AG|KG|OHG|GbR|UG|Co\.|Partner|Söhne|Verlag|e\.\s*V\.)\b|"
            r"[A-Za-zÄÖÜäöüß]\.|"
            r"\(\d{4}\)|"
            r"\d{5}\s+[A-ZÄÖÜ]|"
            r"(?:ist|sind|war|waren|hat|haben|wurde|wurden|zeigt|zeigen|zeigten|berichtet|berichten|schrieb|schrieben|fand|fanden|untersuchten|veröffentlichten)\b)"
        )

        def _de_ua(m: re.Match[str]) -> str:
            before = s[: m.start()]
            after = s[m.end() :]
            if (
                not before.strip()
                or _de_addr_pre.search(before)
                or _de_bad_post.match(after)
            ):
                return m.group(0)
            # Positive evidence BEFORE: either a lowercase German word (verb/adv/prep, NEVER a capitalised name or ')'),
            # or a clause separator ,/;/( inside a clause that already has a lowercase word (never after '(Hrsg.)' or bare author list).
            pre_low_word = bool(
                re.search(r"(?<![A-Za-zÄÖÜäöüß.])\b[a-zäöüß]{2,}\s+$", before)
            )
            pre_punct_clause = bool(re.search(r"(?<!\))[,;(]\s*$", before)) and bool(
                re.search(r"\b[a-zäöüß]{2,}\b", before)
            )
            if not (pre_low_word or pre_punct_clause):
                return m.group(0)
            # Positive evidence AFTER: real word (>=2 letters, not single-letter abbr like O. or m.) or digit
            if not re.match(
                r"^\s+(?:[a-zäöüß]{2,}|[A-ZÄÖÜ][a-zäöüß]{2,}|\d+)(?!\.)", after
            ):
                return m.group(0)
            return "unter anderem"

        rules = (
            (
                "de:abbr",
                r"\binkl\.(?=\s+(?:\d|[A-ZÄÖÜ]|der\b|die\b|das\b|den\b|dem\b|ein))",
                "inklusive",
                0,
            ),
            (
                "de:abbr",
                r"\bzzgl\.(?=\s+(?:\d|[A-ZÄÖÜ]|der\b|die\b|das\b|den\b|dem\b|ein))",
                "zuzüglich",
                0,
            ),
            (
                "de:abbr",
                r"\b[Gg]gf\.(?=\s+\S|[,;])",
                lambda m: (
                    "Gegebenenfalls" if m.group(0)[0].isupper() else "gegebenenfalls"
                ),
                0,
            ),
            (
                "de:abbr",
                r"(?<![A-Za-zÄÖÜäöüß\.])\bu\.\s*a\.(?=\s+[^\s,.;:)!?])",
                _de_ua,
                0,
            ),
            ("de:abbr", r"(?<=\d)\s+Mio\.(?=\s|$|[,;.)!?])", " Millionen", 0),
            ("de:abbr", r"(?<=\d)\s+Mrd\.(?=\s|$|[,;.)!?])", " Milliarden", 0),
            (
                "de:abbr",
                r"(?<!\d)(1)\s+Std\.(?=\s|$|[,;.)!?])",
                lambda m: f"{m.group(1)} Stunde" + ("." if m.end() == len(s) else ""),
                0,
            ),
            ("de:abbr", r"(?<=\d)\s+Std\.(?=\s|$|[,;.)!?])", " Stunden", 0),
            (
                "de:abbr",
                r"(?<!\d)(1)\s+Min\.(?=\s|$|[,;.)!?])",
                lambda m: f"{m.group(1)} Minute" + ("." if m.end() == len(s) else ""),
                0,
            ),
            ("de:abbr", r"(?<=\d)\s+Min\.(?=\s|$|[,;.)!?])", " Minuten", 0),
            ("de:abbr", r"(?<=\d\.)\s*Jh\.(?=\s|$|[,;.)!?])", " Jahrhundert", 0),
            (
                "de:abbr",
                r"([\(,;]\s*)gest\.\s+([12]\d{3}|[1-9]\d{2})(?![\d.,]|\s*(?:mm|cm|m|km|kg|g|€|Euro|Personen|Leute|Stück)\b)",
                r"\1gestorben \2",
                0,
            ),
            # reg. before a year span ONLY (never regional/regulär)
            (
                "de:abbr",
                r"([\(,;]\s*)reg\.\s+((?:[12]\d{3}|[1-9]\d{2})\s*[–\-]\s*(?:[12]\d{3}|[1-9]\d{2}))(?![\d]|\.\d)",
                r"\1regierte \2",
                0,
            ),
            # German compound street suffix (Goethestr. 14 -> Goethestraße 14, Berliner Str. 14 -> Berliner Straße 14)
            (
                "de:abbr",
                r"\b([A-ZÄÖÜ][a-zäöüß]{2,})str\.(?=\s+\d|\s*[,;.)!?]|$)",
                lambda m: f"{m.group(1)}straße" + ("." if m.end() == len(s) else ""),
                0,
            ),
            ("de:abbr", r"(\b[A-ZÄÖÜ][a-zäöüß]{2,}\s+)Str\.(?=\s+\d)", r"\1Straße", 0),
            ("de:abbr", r"\bTel\.(?=:?\s*[\d+])", "Telefon", 0),
            (
                "de:abbr",
                r"\b(Siehe|siehe|vgl\.|Vgl\.)\s+S\.\s+(\d+)",
                r"\1 Seite \2",
                0,
            ),
            ("de:abbr", r"\(Hrsg\.\)", "(Herausgeber)", 0),
            ("de:abbr", r"(?<=,\s)\bHrsg\.(?=$|[\s,;)!?.:])", "Herausgeber", 0),
            ("de:abbr", r"(?<=\bals\s)\bHrsg\.(?=$|[\s,;)!?.:])", "Herausgeber", 0),
        )
        _sub_pre(
            "de:abbr",
            r"\bBd\.\s*(\d+|[IVXL]+)\b",
            r"(?:^|[\(,;:]\s*|\b(?:in|siehe|Siehe|vgl\.|Vgl\.|aus|im|und)\s+)$",
            lambda m, _: f"Band {m.group(1)}",
        )
        _sub_pre(
            "de:abbr",
            r"\bv\.\s*Chr\.(?=\s|$|[,;.)!?])",
            r"(?:\d|Jahrhundert|Jh\.|Jhd\.)\s+$",
            _keep("vor Christus"),
        )
        _sub_pre(
            "de:abbr",
            r"\bn\.\s*Chr\.(?=\s|$|[,;.)!?])",
            r"(?:\d|Jahrhundert|Jh\.|Jhd\.)\s+$",
            _keep("nach Christus"),
        )
    elif lang == "fr":

        def _fr_av(m: re.Match[str]) -> str:
            if re.search(
                r"\b(?:en|vers|depuis|jusqu'en)\s+$", s[: m.start()], re.I
            ) and re.match(r"\d{3,4},?\s*$", m.group(1)):
                return m.group(0)
            return f"{m.group(1)}avenue "

        rules = (
            ("fr:abbr", r"\bc\.-à-d\.(?=\s|$|[,;])", "c'est-à-dire", 0),
            ("fr:abbr", r"\bp\.\s*ex\.(?=\s|$|[,;])", "par exemple", 0),
            (
                "fr:abbr",
                r"(\b\d+(?:\s*(?:bis|ter))?,?\s+|\b(?:l'|L'|à\s+l'|de\s+l'|sur\s+l'))[Aa]v\.\s+(?!J\.-C\.)(?=(?:de\s+la\s+|de\s+l'|du\s+|des\s+|d'|de\s+)?[A-ZÀ-Ý][a-zà-ÿ])",
                _fr_av,
                0,
            ),
            (
                "fr:abbr",
                r"(\b\d+\s+|\b(?:la|La|de\s+la|sur\s+la|à\s+la)\s+)pl\.\s+(?=(?:de|du|des|d'|[A-ZÀ-Ý][a-zà-ÿ]))",
                r"\1place ",
                0,
            ),
            (
                "fr:abbr",
                r"\bpl\.\s+(?=(?:de\s+la|de\s+l'|du|des|d')\s*[A-ZÀ-Ý])",
                "place ",
                0,
            ),
            # bd. / Bd. -> boulevard before Capitalized Street Name (never uppercase BD = bande dessinée!)
            (
                "fr:abbr",
                r"\b([Bb])d\.\s+(?=(?:de|du|des|d'|[A-ZÀ-Ý][a-zà-ÿ]))",
                lambda m: (
                    "Boulevard "
                    if m.group(1) == "B" and m.start() == 0
                    else "boulevard "
                ),
                0,
            ),
            # MM. -> Messieurs ONLY with period before Capitalized Surname (never mm millimeters or bare MM!)
            ("fr:abbr", r"\bMM\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "Messieurs ", 0),
            ("fr:abbr", r"(?<=\d)\s+hab\.(?=\s|$|[,;.)!?])", " habitants", 0),
            (
                "fr:abbr",
                r"\benv\.(?=\s+(?:\d|un\b|une\b|deux\b|trois\b|quatre\b|cinq\b|six\b|sept\b|huit\b|neuf\b|dix\b|vingt\b|trente\b|quarante\b|cinquante\b|soixante\b|cent\b|mille\b))",
                "environ",
                0,
            ),
            ("fr:abbr", r"\b[Tt]él\.(?=:?\s*[\d+])", "téléphone", 0),
            ("fr:abbr", r"(\d+e\s+)éd\.(?=\s|$|[,;.)!?])", r"\1édition", 0),
            ("fr:abbr", r"\b(la|une|et)\s+Cie\b", r"\1 Compagnie", 0),
        )
        _sub_pre(
            "fr:abbr",
            r"\bav\.\s*J\.-C\.(?=\s|$|[,;.)!?])",
            r"(?:\d|siècle|er|e)\s+$",
            _keep("avant Jésus-Christ"),
        )
        _sub_pre(
            "fr:abbr",
            r"\bapr\.\s*J\.-C\.(?=\s|$|[,;.)!?])",
            r"(?:\d|siècle|er|e)\s+$",
            _keep("après Jésus-Christ"),
        )
        _sub_pre(
            "fr:abbr",
            r"\b[Cc]hap\.\s*(\d+|[IVXL]+)\b",
            r"(?:[\(,;:]\s*|\b(?:voir|Voir|cf\.|dans|Dans|au|Au|du|le|et)\s+)$",
            lambda m, _: f"chapitre {m.group(1)}",
        )
        _sub_pre(
            "fr:abbr",
            r"\b[Ff]ig\.\s*(\d+)\b",
            r"(?:[\(,;:]\s*|\b(?:voir|Voir|cf\.|dans|Dans|la|et)\s+)$",
            lambda m, _: f"figure {m.group(1)}",
        )
        _sub_pre(
            "fr:abbr",
            r"\bcf\.(?=\s+(?:p\.|chap\.|fig\.|art\.|supra|infra|tableau|la\b|le\b|les\b|l'|ci-|[A-ZÀ-Ý]))",
            r"(?:^|[\(,;:]\s*)$",
            _keep("voir"),
        )
    elif lang == "it":

        def _it_ord(m: re.Match[str]) -> str:
            n = int(m.group(1))
            if not (1 <= n <= 20):
                return m.group(0)
            return _IT_ORD_F[n] if m.group(2) == "ª" else _IT_ORD_M[n]

        def _it_rom_sec(m: re.Match[str]) -> str:
            v = _ROMAN_VAL.get(m.group(1))
            if not v or v > 20:
                return m.group(0)
            return f"{_IT_ORD_M[v]} secolo" + ("." if m.end() == len(s) else "")

        rules = (
            (
                "it:abbr",
                r"\bGent\.ma(?=\s+(?:[A-ZÀ-Ý]|signor|dottor|ingegner|architetto|professoress|professor))",
                "Gentilissima",
                0,
            ),
            ("it:abbr", r"\b[Ss]ig\.ra\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "signora ", 0),
            ("it:abbr", r"\b[Ss]ig\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "signor ", 0),
            ("it:abbr", r"\b[Dd]ott\.ssa\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "dottoressa ", 0),
            ("it:abbr", r"\b[Dd]ott\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "dottor ", 0),
            ("it:abbr", r"\b[Ii]ng\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "ingegner ", 0),
            (
                "it:abbr",
                r"\b[Aa]rch\.\s+(?!(?:Stato|Storico|Comunale|Nazionale|Generale|Centrale)\b)(?=[A-ZÀ-Ý][a-zà-ÿ])",
                "architetto ",
                0,
            ),
            ("it:abbr", r"\b[Pp]\.zza\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "piazza ", 0),
            ("it:abbr", r"\b[Vv]\.le\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "viale ", 0),
            ("it:abbr", r"\becc\.(?=(?:\s|$|[,;?!.)])(?!\.))", "eccetera", 0),
            (
                "it:abbr",
                r"\bca\.(?=\s+(?:\d|un\b|una\b|due\b|tre\b|quattro\b|cinque\b|sei\b|sette\b|otto\b|nove\b|dieci\b|venti\b|trenta\b|quaranta\b|cinquanta\b|cento\b|mille\b))",
                "circa",
                0,
            ),
            # Roman numeral + sec. -> ordinal secolo; Arabic digits + sec. -> secondo/secondi
            ("it:abbr", r"\b([IVX]{1,4})\s+sec\.(?=\s|$|[,;.)!?])", _it_rom_sec, 0),
            (
                "it:abbr",
                r"(?<!\d)(1)\s+sec\.(?=\s|$|[,;.)!?])",
                lambda m: f"{m.group(1)} secondo" + ("." if m.end() == len(s) else ""),
                0,
            ),
            ("it:abbr", r"(?<=\d)\s+sec\.(?=\s|$|[,;.)!?])", " secondi", 0),
            (
                "it:abbr",
                r"(\d{1,2})ª(\s+)ed\.(?=\s|$|[,;.)!?])",
                lambda m: f"{_IT_ORD_F[int(m.group(1))] if 1 <= int(m.group(1)) <= 20 else m.group(1)+'ª'}{m.group(2)}edizione"
                + ("." if m.end() == len(s) else ""),
                0,
            ),
            ("it:abbr", r"(?<!\d)(\d{1,2})(ª|º)(?=\s|$|[,;.)!?])", _it_ord, 0),
            ("it:abbr", r"\b[Tt]el\.(?=:?\s*[\d+])", "telefono", 0),
        )
        _sub_pre(
            "it:abbr",
            r"\ba\.C\.(?=\s|$|[,;.)!?])",
            r"(?:\d|secolo|sec\.|[IVXL])\s+$",
            _keep("avanti Cristo"),
        )
        _sub_pre(
            "it:abbr",
            r"\bd\.C\.(?=\s|$|[,;.)!?])",
            r"(?:\d|secolo|sec\.|[IVXL])\s+$",
            _keep("dopo Cristo"),
        )
        _sub_pre(
            "it:abbr",
            r"\bpp\.\s*(\d+)",
            r"(?:[\(,;:]\s*|\b(?:vedi|Vedi|cfr\.|alle|da|nelle|le|Le|dalle|Dalle|sulle|e)\s+)$",
            lambda m, _: f"pagine {m.group(1)}",
        )
        _sub_pre(
            "it:abbr",
            r"\b[Aa]rt\.\s*(\d+)",
            r"(?:[\(,;:]\s*|\b(?:vedi|Vedi|cfr\.|ex|dell'|all'|l'|e)\s*)$",
            lambda m, _: f"articolo {m.group(1)}",
        )
        _sub_pre(
            "it:abbr",
            r"\b[Vv]ol\.\s*(\d+|[IVXL]+)\b",
            r"(?:[\(,;:]\s*|\b(?:vedi|Vedi|cfr\.|nel|Nel|del|al|il|e)\s+)$",
            lambda m, _: f"volume {m.group(1)}",
        )
        _sub_pre(
            "it:abbr",
            r"\bcap\.\s*(\d{1,3}|[IVXL]+)\b(?!\d)",
            r"(?:[\(,;:]\s*|\b(?:vedi|Vedi|cfr\.|nel|Nel|del|al|dal|il|e)\s+)$",
            lambda m, _: f"capitolo {m.group(1)}",
        )
        _sub_pre(
            "it:abbr",
            r"\b[Ff]ig\.\s*(\d+)\b",
            r"(?:[\(,;:]\s*|\b(?:vedi|Vedi|cfr\.|nella|alla|la|e)\s+)$",
            lambda m, _: f"figura {m.group(1)}",
        )
    elif lang == "es":

        def _es_ord(m: re.Match[str]) -> str:
            n = int(m.group(1))
            if not (1 <= n <= 20):
                return m.group(0)
            if m.group(2) == "ª":
                return _ES_ORD_F[n]
            w = _ES_ORD_M[n]
            if n in (1, 3) and re.match(r"\s+[a-záéíóúñ]", s[m.end() :]):
                return "primer" if n == 1 else "tercer"
            return w

        def _es_siglo(m: re.Match[str]) -> str:
            v = _ROMAN_VAL.get(m.group(1))
            if not v or v > 21:
                return m.group(0)
            ord_w = _ES_ORD_M[v] if v <= 10 else _es_int(v)
            return f"siglo {ord_w}"

        _es_bib_cue = bool(
            re.search(
                r"\b(?:documento|obra|libro|edición|archivo|carta|manuscrito|catálogo|registro|publicado|publicada|autor|citado|citada|biblioteca|fuente)\b|\b(?:ed|pág|págs|vol|cap)\.",
                s,
                re.I,
            )
        )
        _es_don_names = frozenset(
            {
                "Quijote",
                "Antonio",
                "Carlos",
                "José",
                "Juan",
                "Luis",
                "Miguel",
                "Francisco",
                "Manuel",
                "Pedro",
                "Fernando",
                "Javier",
                "Rafael",
                "Ramón",
                "Alfonso",
                "Enrique",
                "Felipe",
                "Pablo",
                "Andrés",
                "Diego",
                "Jorge",
                "Roberto",
                "Eduardo",
                "Ricardo",
                "Arturo",
                "Ignacio",
                "Vicente",
                "Tomás",
                "Nicolás",
                "Gabriel",
                "Mateo",
                "Santiago",
                "Martín",
                "Emilio",
                "Joaquín",
                "Esteban",
                "Federico",
                "Guillermo",
                "Gustavo",
                "Héctor",
                "Hugo",
                "Jaime",
                "Julio",
                "Marcos",
                "Mariano",
                "Óscar",
                "Raúl",
                "Rodrigo",
                "Rubén",
                "Salvador",
                "Sergio",
                "Víctor",
                "Alejandro",
                "Alberto",
                "Alfredo",
                "Ángel",
                "Benito",
                "César",
                "Cristóbal",
                "Domingo",
                "Ernesto",
                "Eugenio",
                "Félix",
                "Gaspar",
                "Gerardo",
                "Gonzalo",
                "Gregorio",
                "Isidro",
                "Jesús",
                "Lorenzo",
                "Lucas",
                "Mateo",
                "Mauricio",
                "Octavio",
                "Pascual",
                "Patricio",
                "Simón",
            }
        )
        _es_don_pre_cue = re.compile(
            r"(?:\b(?:señor|Señor|estimado|Estimado|querido|Querido|apreciado|Apreciado|ilustrísimo|Ilustrísimo|"
            r"excelentísimo|Excelentísimo|ilmo\.|Ilmo\.|excmo\.|Excmo\.|calle|plaza|colegio|teatro|parque|avenida|paseo)\s+)$"
        )

        def _es_title(base: str) -> Callable[[re.Match[str]], str]:
            def _fn(m: re.Match[str]) -> str:
                at_start = m.start() == 0 or bool(
                    re.search(r"[.!?¿¡]\s+$", s[: m.start()])
                )
                return (base[0].upper() + base[1:] if at_start else base) + " "

            return _fn

        def _es_don(m: re.Match[str]) -> str:
            before = s[: m.start()]
            nxt = m.group(1)
            # Never touch initials ("J. D. Silva", "D. A. López", bare "D. Pérez")
            if re.search(r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñ])[A-ZÁÉÍÓÚÑ]\.\s+$", before):
                return m.group(0)
            if re.match(r"\s+[A-ZÁÉÍÓÚÑ]\.", s[m.end() :]):
                return m.group(0)
            if not (_es_don_pre_cue.search(before) or nxt in _es_don_names):
                return m.group(0)
            at_start = m.start() == 0 or bool(re.search(r"[.!?¿¡]\s+$", before))
            return ("Don " if at_start else "don ") + nxt

        rules = (
            ("es:abbr", r"\bp\.\s*ej\.(?=\s|$|[,;])", "por ejemplo", 0),
            (
                "es:abbr",
                r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñ\.])\bSra\.\s+(?=[A-ZÁÉÍÓÚÑ][a-záéíóúñ])",
                _es_title("señora"),
                0,
            ),
            (
                "es:abbr",
                r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñ\.])\bSrta\.\s+(?=[A-ZÁÉÍÓÚÑ][a-záéíóúñ])",
                _es_title("señorita"),
                0,
            ),
            (
                "es:abbr",
                r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñ\.])\bSr\.\s+(?=(?:D\.\s+)?[A-ZÁÉÍÓÚÑ][a-záéíóúñ])",
                _es_title("señor"),
                0,
            ),
            (
                "es:abbr",
                r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñ\.])\bDra\.\s+(?=[A-ZÁÉÍÓÚÑ][a-záéíóúñ])",
                _es_title("doctora"),
                0,
            ),
            (
                "es:abbr",
                r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñ\.])\bDr\.\s+(?=[A-ZÁÉÍÓÚÑ][a-záéíóúñ])",
                _es_title("doctor"),
                0,
            ),
            (
                "es:abbr",
                r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñ\.])\bDña\.\s+(?=[A-ZÁÉÍÓÚÑ][a-záéíóúñ])",
                _es_title("doña"),
                0,
            ),
            (
                "es:abbr",
                r"(?<![A-Za-zÁÉÍÓÚÑáéíóúñ\.])\bD\.\s+([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)\b",
                _es_don,
                0,
            ),
            (
                "es:abbr",
                r"\bAvda\.\s+(?=(?:de|del|de\s+la|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]))",
                lambda m: "Avenida " if m.start() == 0 else "avenida ",
                0,
            ),
            (
                "es:abbr",
                r"\bUd\.(?=\s|$|[,;.)!?])",
                lambda m: ("Usted" if m.start() == 0 else "usted")
                + ("." if m.end() == len(s) else ""),
                0,
            ),
            (
                "es:abbr",
                r"\bUds\.(?=\s|$|[,;.)!?])",
                lambda m: ("Ustedes" if m.start() == 0 else "ustedes")
                + ("." if m.end() == len(s) else ""),
                0,
            ),
            # s. + Roman numeral ONLY -> siglo <ordinal> (never s. = siguiente!)
            (
                "es:abbr",
                r"(?<![A-Za-z\.])\bs\.\s+([IVX]{1,4})(?=\s|$|[,;.)!?])",
                _es_siglo,
                0,
            ),
            ("es:abbr", r"\bn\.?º\s*(\d+)", r"número \1", 0),
            (
                "es:abbr",
                r"\b[Pp]ágs?\.\s*(\d+)",
                lambda m: ("páginas " if "s" in m.group(0).lower() else "página ")
                + m.group(1),
                0,
            ),
            ("es:abbr", r"\b[Nn]úm\.\s*(\d+)", r"número \1", 0),
            ("es:abbr", r"\bAtte\.(?=[,\s]|$)", "Atentamente", 0),
            ("es:abbr", r"([\(,;]\s*)s\.\s*f\.(?=\s|$|[,;.)!?])", r"\1sin fecha", 0),
            ("es:abbr", r"\b[Rr]ef\.(?=:?\s*\d+)", "referencia", 0),
            (
                "es:abbr",
                r"(\d{1,2})\.?ª(\s+)ed\.(?=\s|$|[,;.)!?])",
                lambda m: f"{_ES_ORD_F[int(m.group(1))] if 1 <= int(m.group(1)) <= 20 else m.group(1)+'ª'}{m.group(2)}edición"
                + ("." if m.end() == len(s) else ""),
                0,
            ),
            ("es:abbr", r"(?<!\d)(\d{1,2})\.?(ª|º)(?=\s|$|[,;.)!?])", _es_ord, 0),
            ("es:abbr", r"\b[Tt]el\.(?=:?\s*[\d+])", "teléfono", 0),
        )
        if _es_bib_cue:
            s = _record(
                trace,
                "es:abbr",
                s,
                re.sub(r"(?<![A-Za-z\.])\bs\.\s*f\.(?=\s|$|[,;.)!?])", "sin fecha", s),
            )
        _sub_pre(
            "es:abbr",
            r"(?<!\w)c/\s*(?=[A-ZÁÉÍÓÚÑ][a-záéíóúñ])",
            r"(?:^|[\(,;:]\s*|\b(?:en|de|por|desde|hacia|hasta|a|calle|dirección)\s+)$",
            lambda m, _: "calle ",
        )
        _sub_pre(
            "es:abbr",
            r"\bcap\.\s*(\d{1,3}|[IVXL]+)\b",
            r"(?:[\(,;:]\s*|\b(?:véase|Véase|ver|Ver|en|del|el|y)\s+)$",
            lambda m, _: f"capítulo {m.group(1)}",
        )
        _sub_pre(
            "es:abbr",
            r"\b[Vv]ol\.\s*(\d+|[IVXL]+)\b",
            r"(?:[\(,;:]\s*|\b(?:véase|Véase|ver|Ver|en|del|el|y)\s+)$",
            lambda m, _: f"volumen {m.group(1)}",
        )
        _sub_pre(
            "es:abbr",
            r"\ba\.\s*C\.(?=\s|$|[,;.)!?])",
            r"(?:\d|siglo|s\.|primero|segundo|tercero|cuarto|quinto|sexto|séptimo|octavo|noveno|décimo|[IVXL])\s+$",
            _keep("antes de Cristo"),
        )
        _sub_pre(
            "es:abbr",
            r"\bd\.\s*C\.(?=\s|$|[,;.)!?])",
            r"(?:\d|siglo|s\.|primero|segundo|tercero|cuarto|quinto|sexto|séptimo|octavo|noveno|décimo|[IVXL])\s+$",
            _keep("después de Cristo"),
        )
    elif lang == "pt":

        def _pt_ord(m: re.Match[str]) -> str:
            n = int(m.group(1))
            if not (1 <= n <= 20):
                return m.group(0)
            return _PT_ORD_F[n] if m.group(2) == "ª" else _PT_ORD_M[n]

        def _pt_num_ord(m: re.Match[str]) -> str:
            n = int(m.group(1))
            return f"número {_pt_int(n)}" if n < 10**6 else f"número {m.group(1)}"

        def _pt_sec(m: re.Match[str]) -> str:
            v = _ROMAN_VAL.get(m.group(2))
            if not v or v > 21:
                return m.group(0)
            word = _PT_ORD_M[v] if v <= 10 else _pt_int(v)
            lead = "Século" if (m.group(1) == "S" and m.start() == 0) else "século"
            return f"{lead} {word}"

        def _pt_title(base: str) -> Callable[[re.Match[str]], str]:
            def _fn(m: re.Match[str]) -> str:
                at_start = m.start() == 0 or bool(
                    re.search(r"[.!?]\s+$", s[: m.start()])
                )
                return (base[0].upper() + base[1:] if at_start else base) + " "

            return _fn

        rules = (
            ("pt:abbr", r"\bSra\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "Senhora ", 0),
            (
                "pt:abbr",
                r"(?<![A-Za-zÀ-ÿ\.])\bDra\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])",
                _pt_title("doutora"),
                0,
            ),
            (
                "pt:abbr",
                r"(?<![A-Za-zÀ-ÿ\.])\bDr\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])",
                _pt_title("doutor"),
                0,
            ),
            (
                "pt:abbr",
                r"(?<![A-Za-zÀ-ÿ\.])\bSr\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])",
                _pt_title("senhor"),
                0,
            ),
            ("pt:abbr", r"\bEng\.\s+(?=[A-ZÀ-Ý][a-zà-ÿ])", "Engenheiro ", 0),
            (
                "pt:abbr",
                r"(?<![A-Za-zÀ-ÿ\.])\b([Ss])éc\.\s+([IVX]{1,4})(?=\s|$|[,;.)!?])",
                _pt_sec,
                0,
            ),
            (
                "pt:abbr",
                r"\bAv\.\s+(?=(?:da|do|de|dos|das|[A-ZÀ-Ý][a-zà-ÿ]))",
                lambda m: "Avenida " if m.start() == 0 else "avenida ",
                0,
            ),
            ("pt:abbr", r"\bn\.?º\s*(\d+)", _pt_num_ord, 0),
            (
                "pt:abbr",
                r"\baprox\.(?=\s+(?:\d|um\b|uma\b|dois\b|duas\b|três\b|quatro\b|cinco\b|seis\b|sete\b|oito\b|nove\b|dez\b|vinte\b|trinta\b|quarenta\b|cinquenta\b|cem\b|mil\b))",
                "aproximadamente",
                0,
            ),
            ("pt:abbr", r"\bp\.\s*ex\.(?=\s|$|[,;])", "por exemplo", 0),
            (
                "pt:abbr",
                r"\b[Pp]ágs?\.\s*(\d+)",
                lambda m: ("páginas " if "s" in m.group(0).lower() else "página ")
                + m.group(1),
                0,
            ),
            ("pt:abbr", r"\b[Rr]ef\.(?=:?\s*\d+)", "referência", 0),
            (
                "pt:abbr",
                r"(\d{1,2})\.?ª(\s+)ed\.(?=\s|$|[,;.)!?])",
                lambda m: f"{_PT_ORD_F[int(m.group(1))] if 1 <= int(m.group(1)) <= 20 else m.group(1)+'ª'}{m.group(2)}edição"
                + ("." if m.end() == len(s) else ""),
                0,
            ),
            ("pt:abbr", r"(?<!\d)(\d{1,2})\.?(ª|º)(?=\s|$|[,;.)!?])", _pt_ord, 0),
            ("pt:abbr", r"\b[Tt]el\.(?=:?\s*[\d+])", "telefone", 0),
        )
        _pt_era_pre = r"(?:\d|século|séc\.|primeiro|segundo|terceiro|quarto|quinto|sexto|sétimo|oitavo|nono|décimo|onze|doze|treze|catorze|quinze|dezesseis|dezessete|dezoito|dezenove|vinte|vinte e um|[IVXL])\s+$"
        _sub_pre(
            "pt:abbr",
            r"\ba\.C\.(?=\s|$|[,;.)!?])",
            _pt_era_pre,
            _keep("antes de Cristo"),
        )
        _sub_pre(
            "pt:abbr",
            r"\bd\.C\.(?=\s|$|[,;.)!?])",
            _pt_era_pre,
            _keep("depois de Cristo"),
        )
        _sub_pre(
            "pt:abbr",
            r"\bcap\.\s*(\d{1,3}|[IVXL]+)\b",
            r"(?:[\(,;:]\s*|\b(?:ver|Ver|veja|Veja|cf\.|no|do|o|e)\s+)$",
            lambda m, _: f"capítulo {m.group(1)}",
        )
        _sub_pre(
            "pt:abbr",
            r"\b[Ff]ig\.\s*(\d+)\b",
            r"(?:[\(,;:]\s*|\b(?:ver|Ver|veja|Veja|cf\.|na|da|a|e)\s+)$",
            lambda m, _: f"figura {m.group(1)}",
        )
        _sub_pre(
            "pt:abbr",
            r"\bcf\.(?=\s+(?:pág\.|págs\.|cap\.|fig\.|art\.|a\b|o\b|as\b|os\b|tabela|quadro|[A-ZÀ-Ý]))",
            r"(?:^|[\(,;:]\s*)$",
            _keep("confira"),
        )
    elif lang == "ru":
        # Strictly case-aware & single-sense guarded (leave unsure cases unchanged!)
        def _ru_cent_prep(m: re.Match[str]) -> str:
            v = _ROMAN_VAL.get(m.group(2))
            return (
                f"{m.group(1)}{_RU_ORD_PREP[v]} веке" if v and v <= 21 else m.group(0)
            )

        def _ru_cent_gen(m: re.Match[str]) -> str:
            v = _ROMAN_VAL.get(m.group(2))
            return f"{m.group(1)}{_RU_ORD_GEN[v]} века" if v and v <= 21 else m.group(0)

        rules = (
            (
                "ru:abbr",
                r"\bи\s+т\.\s*д\.(?=\s|$|[,;!?.)])",
                lambda m: "и так далее"
                + (
                    "."
                    if m.end() == len(s) or re.match(r"\s+[А-ЯЁA-Z]", s[m.end() :])
                    else ""
                ),
                0,
            ),
            (
                "ru:abbr",
                r"\bи\s+т\.\s*п\.(?=\s|$|[,;!?.)])",
                lambda m: "и тому подобное"
                + (
                    "."
                    if m.end() == len(s) or re.match(r"\s+[А-ЯЁA-Z]", s[m.end() :])
                    else ""
                ),
                0,
            ),
            ("ru:abbr", r"\bт\.\s*е\.(?=\s|$|[,;!?.)])", "то есть", 0),
            # Centuries with explicit preposition agreement: "в IV в." -> "в четвёртом веке", "с/до/от IV в." -> "с четвёртого века"
            (
                "ru:abbr",
                r"(\b[Вв]о?\s+)([IVX]{1,4})\s+в\.(?=\s|$|[,;!?.)])",
                _ru_cent_prep,
                0,
            ),
            (
                "ru:abbr",
                r"(\b(?:до|с|со|от|конца|начала|середины)\s+)([IVX]{1,4})\s+в\.(?=\s|$|[,;!?.)])",
                _ru_cent_gen,
                0,
            ),
            # Address abbreviations ONLY with explicit case/address cue: ул., д., кв., в г. <City>
            ("ru:abbr", r"(\b(?:на|по)\s+)ул\.\s+(?=[А-ЯЁ][а-яё])", r"\1улице ", 0),
            ("ru:abbr", r"(\b(?:с|от|до)\s+)ул\.\s+(?=[А-ЯЁ][а-яё])", r"\1улицы ", 0),
            (
                "ru:abbr",
                r"([,;]\s*)д\.\s*(\d+[а-яА-Я]?)(?=\s|$|[,;.)!?])",
                r"\1дом \2",
                0,
            ),
            ("ru:abbr", r"([,;]\s*)кв\.\s*(\d+)(?=\s|$|[,;.)!?])", r"\1квартира \2", 0),
            ("ru:abbr", r"(\b[Вв]\s+)г\.\s+(?=[А-ЯЁ][а-яё]{2,})", r"\1городе ", 0),
            (
                "ru:abbr",
                r"(?<!\d\s)(?<!\d)\bсм\.(?=\s+(?:гл\.|стр\.|с\.|рис\.|табл\.|также|ниже|выше|раздел|пункт|приложение|ст\.|подробнее|в\s|на\s))",
                "смотрите",
                0,
            ),
            ("ru:abbr", r"(?<=\()\s*см\.(?=\s+[А-Яа-яЁё0-9])", "смотрите", 0),
        )
        _sub_pre(
            "ru:abbr",
            r"\bдо\s+н\.\s*э\.(?=\s|$|[,;!?.)])",
            r"(?:\d|г\.|в\.|вв\.|век[аеу]?|[IVXL])\s+$",
            _keep("до нашей эры"),
        )
        _sub_pre(
            "ru:abbr",
            r"\bн\.\s*э\.(?=\s|$|[,;!?.)])",
            r"(?<!до\s)(?:\d|г\.|в\.|вв\.|век[аеу]?|[IVXL])\s+$",
            _keep("нашей эры"),
        )
        _sub_pre("ru:abbr", r"\bнапр\.(?=,)", r"(?:^|[\(,;]\s*)$", _keep("например"))
        _sub_pre("ru:abbr", r"\bнапр\.(?=\s)", r"\(\s*$", _keep("например"))
        _sub_pre(
            "ru:abbr",
            r"\bнапр\.(?=\s+(?:в|на|с|к|при|для|по)\b)",
            r"[,;]\s*$",
            _keep("например"),
        )
        _sub_pre(
            "ru:abbr",
            r"\bок\.(?=\s+(?:\d|часа\b|часов\b|года\b|лет\b|недели\b|месяца\b|дня\b|дней\b|минут|километра|метра|тысяч|сотни))",
            r"(?:[\(,;]\s*|[А-Яа-яЁё0-9]\s+)$",
            _keep("около"),
        )
    elif lang == "ar":
        _ar_list_stop = (
            r"(?!(?:الأول|الثاني|الثالث|الرابع|الخيار|الإجابة|جميع|كل|لا|نعم)\b)"
        )
        # Expand ق.م. after digits OR Arabic century phrase ("القرن الرابع ق.م.") FIRST so one-letter title rules never fire inside it
        _sub_pre(
            "ar:abbr",
            r"ق\.م\.?(?=\s|$|[.،؛)])",
            r"(?:\d|(?:القرن|قرن)\s+[\u0621-\u064a]+)\s+$",
            _keep("قبل الميلاد"),
        )
        rules = (
            (
                "ar:abbr",
                r"(\d{2,4}\s+)هـ\.?(?=\s|$|[.،؛)])",
                lambda m: f"{m.group(1)}هجري"
                + ("." if m.group(0).endswith(".") and m.end() == len(s) else ""),
                0,
            ),
            (
                "ar:abbr",
                r"((?:سنة|عام)\s+\d{2,4}\s+)م\.?(?=\s|$|[.،؛)])",
                lambda m: f"{m.group(1)}ميلادي"
                + ("." if m.group(0).endswith(".") and m.end() == len(s) else ""),
                0,
            ),
            # One-letter titles: NEVER fire inside a longer dotted abbreviation (negative lookbehind for letter+dot)
            (
                "ar:abbr",
                rf"(?<![\w.])(?<!\d\s)(و?)أ\.\s+{_ar_list_stop}(?=[\u0621-\u064a]{{2,}})",
                r"\1الأستاذ ",
                0,
            ),
            (
                "ar:abbr",
                rf"(?<![\w.])(?<!\d\s)(و?)د\.\s+{_ar_list_stop}(?=[\u0621-\u064a]{{2,}})",
                r"\1الدكتور ",
                0,
            ),
            (
                "ar:abbr",
                rf"(?<![\w.])(?<!\d\s)(و?)م\.\s+{_ar_list_stop}(?=[\u0621-\u064a]{{2,}})",
                r"\1المهندس ",
                0,
            ),
            ("ar:abbr", r"(?<![\w.])ص\.ب\.?(?=:?\s*\d)", "صندوق بريد", 0),
            ("ar:abbr", r"(?<![\w.])(?<!\d\s)ص\.\s*(\d+)", r"صفحة \1", 0),
            ("ar:abbr", r"(?<![\w.])(?<!\d\s)ج\.\s*(\d{1,2})(?!\d)", r"جزء \1", 0),
            ("ar:abbr", r"(?<![\w.])(?<!\d\s)مج\.\s*(\d+)", r"مجلد \1", 0),
            ("ar:abbr", r"(?<![\w.])(?<!\d\s)ط\.\s*(\d{1,2})(?!\d)", r"طبعة \1", 0),
            (
                "ar:abbr",
                r"(?<![\w.])(?<!\d\s)ش\.\s+(?=[\u0621-\u064a]{2,})",
                "شارع ",
                0,
            ),
            ("ar:abbr", r"(?<=\d)\s*ر\.س\.?(?=\s|$|[.،؛)])", " ريال سعودي", 0),
            ("ar:abbr", r"(?<=\d)\s*د\.إ\.?(?=\s|$|[.،؛)])", " درهم إماراتي", 0),
            ("ar:abbr", r"(?<=\d)\s*ج\.م\.?(?=\s|$|[.،؛)])", " جنيه مصري", 0),
            (
                "ar:abbr",
                r"(?<![\w.])ت\.(?=:?\s*(?:\+\d|0\d{6,}|\d{2,4}[\s\-]\d{2,4}[\s\-]\d{2,4}|\d{7,}))",
                "هاتف",
                0,
            ),
        )
    elif lang == "hi":
        _hi_stop = r"(?!(?:बिना|अकेला|के|का|की|में|पर|से|और|या|है|था)(?=\s|$|[।.,?!]))"
        rules = (
            ("hi:abbr", r"(?<!\w)उ\.प्र\.", "उत्तर प्रदेश", 0),
            ("hi:abbr", r"(?<!\w)म\.प्र\.", "मध्य प्रदेश", 0),
            ("hi:abbr", r"(?<=\d)\s+ई\.पू\.", " ईसा पूर्व", 0),
            (
                "hi:abbr",
                r"(?<!\w)ई\.पू\.(?=\s+[^\s।]+\s+(?:शताब्दी|सदी))",
                "ईसा पूर्व",
                0,
            ),
            (
                "hi:abbr",
                rf"(?<!\w)पं\.\s+{_hi_stop}(?=[\u0904-\u0963]{{2,}})",
                "पंडित ",
                0,
            ),
            (
                "hi:abbr",
                rf"(?<!\w)स्व\.\s+{_hi_stop}(?=[\u0904-\u0963]{{2,}})",
                "स्वर्गीय ",
                0,
            ),
            ("hi:abbr", r"(?<!\w)नं\.\s*(\d+)", r"नंबर \1", 0),
            ("hi:abbr", r"(?<!\w)अनु\.\s*(\d+)", r"अनुच्छेद \1", 0),
            ("hi:abbr", r"(?<!\w)पृ\.\s*(\d+)", r"पृष्ठ \1", 0),
            ("hi:abbr", r"(?<!\w)क्र\.\s*(\d+)", r"क्रमांक \1", 0),
            ("hi:abbr", r"(?<!\w)रु\.\s*(\d+)", r"रुपये \1", 0),
        )
    elif lang == "ur":
        rules = (
            ("ur:abbr", r"(?<=\d)\s+ق\.م\.?(?=\s|$|[.۔،)])", " قبل مسیح", 0),
            ("ur:abbr", r"(?<!\w)ق\.م\.?(?=\s+[^\s۔]+\s+صدی)", "قبل مسیح", 0),
            ("ur:abbr", r"(\d{2,4}\s+)ع\.(?=\s|$|[.۔،)])", r"\1عیسوی", 0),
            ("ur:abbr", r"(\d{2,4}\s+)ھ\.(?=\s|$|[.۔،)])", r"\1ہجری", 0),
            ("ur:abbr", r"(?<!\w)(?<!\d\s)ص\.\s*(\d+)", r"صفحہ \1", 0),
            ("ur:abbr", r"(?<!\w)(?<!\d\s)ج\.\s*(\d{1,2})(?!\d)", r"جلد \1", 0),
            ("ur:abbr", r"(?<!\w)(?<!\d\s)ن\.\s*(\d+)", r"نمبر \1", 0),
            ("ur:abbr", r"(?<!\w)رو\.\s*(\d+)", r"روپے \1", 0),
        )
    elif lang == "id":
        rules = (
            ("id:abbr", r"\bSdr\.\s+(?=[A-Z][a-z])", "Saudara ", 0),
            ("id:abbr", r"\bJl\.\s+(?=[A-Z][a-z])", "Jalan ", 0),
            ("id:abbr", r"(?<![A-Za-z\.])\ba\.n\.(?=\s+[A-Za-z]{2,})", "atas nama", 0),
            (
                "id:abbr",
                r"(?<=\S)\s+s\.d\.(?=\s+(?:\d|[A-Z][a-z]+))",
                " sampai dengan",
                0,
            ),
            ("id:abbr", r"\b[Hh]lm\.\s*(\d+)", r"halaman \1", 0),
            ("id:abbr", r"\b[Tt]elp\.(?=:?\s*[\d+])", "telepon", 0),
            ("id:abbr", r"\bps\.\s*(\d+)", r"pasal \1", 0),
            ("id:abbr", r"\bYth\.(?=\s+[A-Z])", "Yang terhormat", 0),
            ("id:abbr", r"\bKec\.\s+(?=[A-Z][a-z])", "Kecamatan ", 0),
            ("id:abbr", r"\bKab\.\s+(?=[A-Z][a-z])", "Kabupaten ", 0),
            # Indonesian timezones ONLY directly after a clock time (e.g. "pukul 15.30 WIB", "10:00 WIB")
            ("id:abbr", r"(?<=\d[.:]\d\d)\s+WIB\b", " Waktu Indonesia Barat", 0),
            ("id:abbr", r"(?<=\d[.:]\d\d)\s+WITA\b", " Waktu Indonesia Tengah", 0),
            ("id:abbr", r"(?<=\d[.:]\d\d)\s+WIT\b", " Waktu Indonesia Timur", 0),
        )

        def _sub_bag(m: re.Match[str]) -> str:
            if re.search(
                r"\b(?:a|an|the|my|his|her|this|that)\s+$", s[: m.start()], re.I
            ):
                return m.group(0)
            return "bagian"

        s = _record(
            trace,
            "id:abbr",
            s,
            re.sub(r"\bbag\.(?=\s+(?:\d+|[A-Z][a-z]{2,}))", _sub_bag, s),
        )
    elif lang == "ko":
        rules = (
            (
                "ko:abbr",
                r"(?<!['\"“])\bNo\.\s*(\d+)(?!\d|\s*(?:명이|개가|번이|년\s))",
                r"넘버 \1",
                0,
            ),
        )
    elif lang == "ja":
        rules = (("ja:abbr", r"(?<![A-Za-z0-9.])p\.\s*(\d+)", r"\1ページ", 0),)

    for rname, pat, repl, flags in rules:
        if isinstance(repl, str) and "\\" not in repl and not repl.endswith("."):

            def _keep_eos(m: re.Match[str], _r: str = repl, _src: str = s) -> str:
                return _r + (
                    "." if m.group(0).endswith(".") and m.end() == len(_src) else ""
                )

            s = _record(trace, rname, s, re.sub(pat, _keep_eos, s, flags=flags))
        else:
            s = _record(trace, rname, s, re.sub(pat, repl, s, flags=flags))
    return s


def _apply_units_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    """Expand ONLY units evidenced as misread in stress v1 / reliability v1 (strictly after a number)."""
    s = text
    # Every pattern requires a preceding digit so bare words are never touched.
    unit_tables: Dict[str, Sequence[Tuple[str, object]]] = {
        "en": (
            (
                r"(\d+(?:\.\d+)?)\s*mcg\b",
                lambda m: f"{m.group(1)} microgram"
                + ("" if m.group(1) == "1" else "s"),
            ),
            (
                r"(\d+(?:\.\d+)?)\s*mL\b",
                lambda m: f"{m.group(1)} milliliter"
                + ("" if m.group(1) == "1" else "s"),
            ),
            (
                r"(?<!\d/)\b(\d+(?:\.\d+)?)\s*tsp\.(?=\s|$|[,;!?])",
                lambda m: f"{m.group(1)} teaspoon" + ("" if m.group(1) == "1" else "s"),
            ),
            (
                r"(?<!\d/)\b(\d+(?:\.\d+)?)\s*tbsp\.(?=\s|$|[,;!?])",
                lambda m: f"{m.group(1)} tablespoon"
                + ("" if m.group(1) == "1" else "s"),
            ),
        ),
        "de": (
            (r"(\d+(?:,\d+)?)\s*km/h\b", r"\1 Kilometer pro Stunde"),
            (r"(\d+(?:,\d+)?)\s*m(?:²|2)(?![A-Za-z0-9])", r"\1 Quadratmeter"),
            (
                r"(\d+(?:,\d+)?)\s*ms\b",
                lambda m: f"{m.group(1)} Millisekunde"
                + ("" if m.group(1) == "1" else "n"),
            ),
            (r"(\d+(?:,\d+)?)\s*°\s*C\b", r"\1 Grad Celsius"),
        ),
        "fr": (
            (r"(\d+(?:,\d+)?)\s*km/h\b", r"\1 kilomètres par heure"),
            (r"(\d+(?:,\d+)?)\s*m(?:²|2)(?![A-Za-z0-9])", r"\1 mètres carrés"),
            (r"(\d+(?:,\d+)?)\s*ms\b", r"\1 millisecondes"),
        ),
        "es": (
            (r"(\d+(?:,\d+)?)\s*km/h\b", r"\1 kilómetros por hora"),
            (r"(\d+(?:,\d+)?)\s*m(?:²|2)(?![A-Za-z0-9])", r"\1 metros cuadrados"),
            (r"(\d+(?:,\d+)?)\s*ms\b", r"\1 milisegundos"),
        ),
        "it": (
            (r"(\d+(?:,\d+)?)\s*km/h\b", r"\1 chilometri all'ora"),
            (r"(\d+(?:,\d+)?)\s*m(?:²|2)(?![A-Za-z0-9])", r"\1 metri quadrati"),
            (r"(\d+(?:,\d+)?)\s*ms\b", r"\1 millisecondi"),
        ),
        "pt": (
            (r"(\d+(?:,\d+)?)\s*km/h\b", r"\1 quilômetros por hora"),
            (r"(\d+(?:,\d+)?)\s*m(?:²|2)(?![A-Za-z0-9])", r"\1 metros quadrados"),
            (r"(\d+(?:,\d+)?)\s*ms\b", r"\1 milissegundos"),
        ),
        "ru": (
            (r"(\d+(?:,\d+)?)\s*км/ч(?![А-Яа-яЁё])", r"\1 километров в час"),
            (r"(\d+(?:,\d+)?)\s*ТБ(?![А-Яа-яЁё])", r"\1 терабайт"),
        ),
        "ar": (
            (r"(\d+(?:\.\d+)?)\s*كم/س(?![\u0621-\u064a])", r"\1 كيلومتر في الساعة"),
            (r"(\d+(?:\.\d+)?)\s*كم(?:²|2)(?![\u0621-\u064a0-9])", r"\1 كيلومتر مربع"),
            (r"(\d+(?:\.\d+)?)\s*كجم(?![\u0621-\u064a])", r"\1 كيلوغرام"),
            (r"(\d+(?:\.\d+)?)\s*كم(?![\u0621-\u064a/²³23])", r"\1 كيلومتر"),
            (r"(\d+(?:\.\d+)?)\s*مم(?![\u0621-\u064a])", r"\1 مليمتر"),
            (r"(\d+(?:\.\d+)?)\s*مل(?![\u0621-\u064a])", r"\1 مليلتر"),
        ),
        "hi": (
            (
                r"(\d+(?:\.\d+)?)\s*किमी/घंटा(?![\u0904-\u0963\u0966-\u097f])",
                r"\1 किलोमीटर प्रति घंटा",
            ),
            (
                r"(\d+(?:\.\d+)?)\s*किग्रा(?![\u0904-\u0963\u0966-\u097f])",
                r"\1 किलोग्राम",
            ),
            (
                r"(\d+(?:\.\d+)?)\s*किमी(?![\u0904-\u0963\u0966-\u097f/])",
                r"\1 किलोमीटर",
            ),
        ),
        "id": (
            (r"(\d+(?:,\d+)?)\s*kWh\b", r"\1 kilowatt jam"),
            (r"(\d+(?:,\d+)?)\s*°\s*C\b", r"\1 derajat Celsius"),
            (r"(\d+(?:,\d+)?)\s*km/jam\b", r"\1 kilometer per jam"),
            (r"(\d+(?:,\d+)?)\s*m(?:²|2)(?![A-Za-z0-9])", r"\1 meter persegi"),
        ),
        "zh": (
            (r"(\d+(?:\.\d+)?)\s*kg(?![A-Za-z/])", r"\1千克"),
            (r"(\d+(?:\.\d+)?)\s*km(?![A-Za-z/²³23])", r"\1公里"),
            (r"(\d+(?:\.\d+)?)\s*mL(?![A-Za-z/])", r"\1毫升"),
            (r"(\d+(?:\.\d+)?)\s*mm(?![A-Za-z/])", r"\1毫米"),
        ),
        "ja": (
            (r"(\d+(?:\.\d+)?)\s*mL(?![A-Za-z/])", r"\1ミリリットル"),
            (r"(\d+(?:\.\d+)?)\s*kg(?![A-Za-z/])", r"\1キログラム"),
            (r"(\d+(?:\.\d+)?)\s*km(?![A-Za-z/²³23])", r"\1キロメートル"),
            (r"(\d+(?:\.\d+)?)\s*mm(?![A-Za-z/])", r"\1ミリメートル"),
        ),
        "ko": (
            (r"(\d+(?:\.\d+)?)\s*km(?:²|2)(?![A-Za-z0-9/])", r"\1제곱킬로미터"),
            (r"(\d+(?:\.\d+)?)\s*°\s*C(?![A-Za-z])", r"\1도"),
            (r"(\d+(?:\.\d+)?)\s*mL(?![A-Za-z/])", r"\1밀리리터"),
            (r"(\d+(?:\.\d+)?)\s*kg(?![A-Za-z/])", r"\1킬로그램"),
            (r"(\d+(?:\.\d+)?)\s*km(?![A-Za-z/²³23])", r"\1킬로미터"),
            (r"(\d+(?:\.\d+)?)\s*mm(?![A-Za-z/])", r"\1밀리미터"),
        ),
    }
    for pat, repl in unit_tables.get(lang, ()):
        s = _record(trace, f"{lang}:unit", s, re.sub(pat, repl, s))
    return s


def _apply_versions_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    if lang not in _V2_VERSION_WORD:
        return text
    ver_w, pt_w = _V2_VERSION_WORD[lang]
    int_fn = _INT_SPELL.get(lang)
    sp = "" if lang in ("zh", "ja") else " "

    def _part(p: str) -> str:
        n = int(p)
        if lang == "ar":
            return arabic_number(n)
        if int_fn is not None and n < 1000:
            return int_fn(n)
        return p

    def _sub(m: re.Match[str]) -> str:
        parts = [g for g in m.groups() if g is not None]
        body = f"{sp}{pt_w}{sp}".join(_part(p) for p in parts)
        before = text[: m.start()].rstrip().casefold()
        # Avoid doubling "Version Version" when already preceded by the version word (or Russian case forms)
        if before.endswith(ver_w.casefold()) or (
            lang == "ru" and re.search(r"\bверси[яиюей]$", before)
        ):
            return body
        w = ver_w
        if lang == "ru":
            # Case agreement for Russian prepositions ("до v2.6.3" -> "до версии ...")
            if re.search(
                r"\b(?:до|для|от|после|без|из|кроме|вместо|с|со|к|в|при|о|об)$", before
            ):
                w = "версии"
            elif re.search(r"\bна$", before):
                w = "версию"
        return f"{w}{sp}{body}"

    return _record(trace, f"{lang}:version", text, _V2_VERSION.sub(_sub, text))


def _apply_fractions_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    if lang not in ("en", "de", "zh", "ja", "ko", "ar"):
        return text
    s = text
    if lang == "en":
        # Mixed numbers before the fraction rules, which would read "1 1/2 tsp." as "1 half a teaspoon"
        def _en_mixed(m: re.Match[str]) -> str:
            frac = _V2_EN_FRAC_WORDS.get((int(m.group(2)), int(m.group(3))))
            if not frac:
                return m.group(0)
            # Keep subtraction in "1-1/2 = 0.5", but a unit still indicates
            # a mixed number in e.g. "1 tsp. + 1-1/2 cups".
            if (
                s[m.end(1)] == "-"
                and not _V2_EN_MEASURE_AFTER.match(s, m.end(3))
                and (
                    _V2_EN_MATH_BEFORE.search(s, 0, m.start())
                    or _V2_EN_MATH_AFTER.match(s, m.end(3))
                )
            ):
                return m.group(0)
            unit = {"tsp": " teaspoons", "tbsp": " tablespoons"}.get(m.group(4), "")
            return f"{m.group(1)} and {frac}{unit}"

        s = _record(trace, "en:mixed_number", s, _V2_EN_MIXED_RE.sub(_en_mixed, s))

        # Natural English cooking/measure fractions FIRST ("1/2 tsp." -> "half a teaspoon", "3/4 cup" -> "three quarters of a cup")
        def _en_cook_frac(m: re.Match[str]) -> str:
            a, b, unit_raw = int(m.group(1)), int(m.group(2)), m.group(3)
            if (a, b) not in _V2_FRAC_ALLOW or _V2_DATE_CUE_BEFORE.search(
                s[: m.start()]
            ):
                return m.group(0)
            u_low = unit_raw.lower().rstrip(".")
            u_full = {
                "tsp": "teaspoon",
                "tbsp": "tablespoon",
                "cup": "cup",
                "teaspoon": "teaspoon",
                "tablespoon": "tablespoon",
            }[u_low]
            if (a, b) == (1, 2):
                if u_low == "cup" and not re.match(r"\s+of\b", s[m.end() :], re.I):
                    return "one half cup"
                return f"half a {u_full}"
            if (a, b) == (1, 4):
                return (
                    f"a quarter {u_full}" if u_full != "cup" else "a quarter of a cup"
                )
            w = _V2_EN_FRAC_WORDS.get((a, b))
            if not w:
                return m.group(0)
            return f"{w} of a {u_full}"

        s = _record(
            trace,
            "en:fraction",
            s,
            re.sub(
                r"(?<![\d/])(\d{1,2})/(\d{1,2})\s+(tsp\.|tbsp\.|cup|teaspoon|tablespoon)(?=\s|$|[,;!?])",
                _en_cook_frac,
                s,
            ),
        )

    def _sub(m: re.Match[str]) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        if (a, b) not in _V2_FRAC_ALLOW:
            return m.group(0)
        # Never touch date contexts ("on 3/4", "born 5/8", etc.)
        if _V2_DATE_CUE_BEFORE.search(s[: m.start()]):
            return m.group(0)
        if lang == "en":
            return _V2_EN_FRAC_WORDS.get((a, b), m.group(0))
        if lang == "de":
            return _V2_DE_FRAC_WORDS.get((a, b), m.group(0))
        if lang == "ar":
            return _V2_AR_FRAC_WORDS.get((a, b), m.group(0))
        if lang == "zh":
            return f"{_zh_int(b)}分之{_zh_int(a)}"
        if lang == "ja":
            return f"{_zh_int(b)}分の{_zh_int(a)}"
        if lang == "ko":
            return f"{_ko_int(b)}분의 {_ko_int(a)}"
        return m.group(0)

    return _record(trace, f"{lang}:fraction", s, _V2_FRAC_RE.sub(_sub, s))


def _apply_ranges_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    if lang not in _V2_RANGE_TO:
        return text
    to_w = _V2_RANGE_TO[lang]
    return _record(
        trace,
        f"{lang}:range",
        text,
        _V2_RANGE.sub(lambda m: f"{m.group(1)}{to_w}{m.group(2)}", text),
    )


def _apply_thousands_and_decimals_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    """Locale-aware thousands & decimals (only where evidenced as misread and case/gender-safe)."""
    s = text

    # 0. Combined locale thousands + comma-decimal FIRST (e.g. "1.946,25", "1 250,75") so decimals aren't stranded!
    if lang in ("de", "it"):
        speller, dec_w = _INT_SPELL[lang], _V2_DECIMAL_WORD[lang]

        def _eu_th_dec(m: re.Match[str]) -> str:
            iv = int(m.group(1).replace(".", ""))
            if iv >= 10**9:
                return m.group(0)
            return f"{speller(iv)} {dec_w} {_spell_digits(m.group(2), lang)}"

        s = _record(
            trace,
            f"{lang}:decimal",
            s,
            re.sub(
                r"(?<![\d.])(\d{1,3}(?:\.\d{3})+),(\d{1,2})(?![\d.,])", _eu_th_dec, s
            ),
        )
    elif lang == "fr":
        dec_w = _V2_DECIMAL_WORD["fr"]

        def _fr_th_dec(m: re.Match[str]) -> str:
            iv = int(m.group(1).replace(" ", "").replace("\u00a0", ""))
            if iv >= 10**9:
                return m.group(0)
            fp = m.group(2)
            frac_w = (
                _fr_int(int(fp))
                if (len(fp) == 2 and not fp.startswith("0"))
                else _spell_digits(fp, "fr")
            )
            return f"{_fr_int(iv)} {dec_w} {frac_w}"

        s = _record(
            trace,
            "fr:decimal",
            s,
            re.sub(
                r"(?<![\d.,])(\d{1,3}(?:[ \u00a0]\d{3})+),(\d{1,2})(?![\d.,])",
                _fr_th_dec,
                s,
            ),
        )

    # 0b. Currency-prefixed numbers that MUST consume the currency symbol/code so letters NEVER glue to number words!
    if lang == "id":
        # Rp12.500 / Rp 12.500 -> dua belas ribu lima ratus rupiah
        def _id_rp(m: re.Match[str]) -> str:
            n = int(m.group(1).replace(".", ""))
            return f"{_id_int(n)} rupiah" if n < 10**12 else m.group(0)

        s = _record(
            trace,
            "id:currency_rp",
            s,
            re.sub(
                r"(?<![A-Za-z])Rp\.?\s*(\d{1,3}(?:\.\d{3})+|\d+)(?![A-Za-z\d,]|\.\d)",
                _id_rp,
                s,
            ),
        )
    elif lang == "zh":
        # ￥6,830 / ¥6,830 -> 六千八百三十元
        def _zh_yuan(m: re.Match[str]) -> str:
            n = int(m.group(1).replace(",", ""))
            return f"{_zh_int(n)}元" if n < 10**8 else m.group(0)

        s = _record(trace, "zh:currency_yuan", s, _V2_YUAN_YEN_INTEGER.sub(_zh_yuan, s))

        # Chinese clock time HH:MM (e.g. "15:30" -> "十五点三十分", never 3-part "15:30:45" or ratios!)
        def _zh_time(m: re.Match[str]) -> str:
            h, mi = int(m.group(1)), int(m.group(2))
            if mi == 0:
                return f"{_zh_int(h)}点"
            if mi < 10:
                return f"{_zh_int(h)}点零{_zh_int(mi)}分"
            return f"{_zh_int(h)}点{_zh_int(mi)}分"

        s = _record(
            trace,
            "zh:time",
            s,
            re.sub(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])", _zh_time, s),
        )

    # 1. Locale thousands separators (NEVER preceded by an unconsumed letter or currency symbol!)
    if lang == "en":
        # Comma-grouped integers (e.g. "1,024." -> "one thousand twenty-four.")
        def _en_th(m: re.Match[str]) -> str:
            n = int(m.group(0).replace(",", ""))
            return _en_int(n) if n < 10**9 else m.group(0)

        s = _record(
            trace,
            "en:thousands",
            s,
            re.sub(r"(?<![A-Za-z\d.,$£€¥])\b\d{1,3}(?:,\d{3})+\b(?![.,]\d)", _en_th, s),
        )
    elif lang in ("de", "it", "id"):
        speller = _INT_SPELL[lang]

        def _dot_th(m: re.Match[str]) -> str:
            n = int(m.group(0).replace(".", ""))
            return speller(n) if n < 10**9 else m.group(0)

        s = _record(
            trace,
            f"{lang}:thousands",
            s,
            re.sub(
                r"(?<![A-Za-z\d.$£€¥])\d{1,3}(?:\.\d{3})+(?![A-Za-z\d]|\.\d|,\d)",
                _dot_th,
                s,
            ),
        )
    elif lang in ("es", "pt"):
        # Spell dot-thousands fully in words (never leave raw dot-stripped digits like "6420" which garble!);
        # agree hundreds 200..999 (and pt "uma", "duas") in gender ONLY on explicit feminine allowlist; default masculine.
        fem_re = _ES_FEM_NEXT if lang == "es" else _PT_FEM_NEXT
        g_speller = _es_int_gender if lang == "es" else _pt_int_gender

        def _espt_th(m: re.Match[str]) -> str:
            raw = m.group(0)
            n = int(raw.replace(".", ""))
            if n >= 10**9:
                return raw
            fem = bool(fem_re.match(s[m.end() :]))
            return g_speller(n, fem)

        s = _record(
            trace,
            f"{lang}:thousands",
            s,
            re.sub(
                r"(?<![A-Za-z\d.$€£¥])\d{1,3}(?:\.\d{3})+(?![A-Za-z\d]|\.\d|,\d)",
                _espt_th,
                s,
            ),
        )
    elif lang == "fr":
        # Space-grouped thousands (e.g. "15 000", "26 000")
        def _fr_th(m: re.Match[str]) -> str:
            n = int(m.group(0).replace(" ", "").replace("\u00a0", ""))
            return _fr_int(n) if n < 10**9 else m.group(0)

        s = _record(
            trace,
            "fr:thousands",
            s,
            re.sub(
                r"(?<![A-Za-z\d.,$€£¥])\d{1,3}(?:[ \u00a0]\d{3})+(?!\d|,\d)", _fr_th, s
            ),
        )
    elif lang == "ru":
        # Space-grouped Russian thousands (e.g. "12 480 картин" -> "двенадцать тысяч четыреста восемьдесят картин")
        # Leave unchanged after oblique prepositions (около/из/от/с/до/к/по/в/на/при/над/под/перед/между/для/без) when case differs!
        _ru_oblique = re.compile(
            r"\b(?:около|из|от|с|со|до|к|ко|по|в|во|на|при|над|под|перед|между|для|без|более|менее|свыше)\s+$",
            re.I,
        )

        def _ru_th(m: re.Match[str]) -> str:
            if _ru_oblique.search(s[: m.start()]):
                return m.group(0)
            n = int(m.group(0).replace(" ", "").replace("\u00a0", ""))
            return _ru_int(n) if n < 10**9 else m.group(0)

        s = _record(
            trace,
            "ru:thousands",
            s,
            re.sub(
                r"(?<![A-Za-zА-Яа-яЁё\d.,$€£¥₽])\d{1,3}(?:[ \u00a0]\d{3})+(?!\d|,\d|\.\d)",
                _ru_th,
                s,
            ),
        )
    elif lang == "ko":

        def _ko_th(m: re.Match[str]) -> str:
            n = int(m.group(0).replace(",", ""))
            return _ko_int(n) if n < 10**9 else m.group(0)

        s = _record(
            trace,
            "ko:thousands",
            s,
            re.sub(r"(?<![A-Za-z\d.,$€£¥₩])\d{1,3}(?:,\d{3})+(?![.,]\d)", _ko_th, s),
        )
    elif lang == "ja":
        # Sports scores (e.g. "試合は4:2で" -> "試合は四対二で") ONLY with explicit sports words, never stealing clock times
        _ja_sports_cue = re.compile(
            r"(?:試合|勝|負|得点|対|スコア|逆転|引き分け|決勝|準決勝|予選|リーグ|大会|チーム|選手|ゴール|失点|セット|イニング|サッカー|野球|テニス|バレー|バスケ|ラグビー)"
        )
        _ja_ratio_cue = re.compile(
            r"(?:比率|割合|縮尺|模型|画面|アスペクト比|縦横比|解像度)"
        )
        _ja_time_post = re.compile(
            r"^(?:に|から|まで|頃|ごろ|発|着|過ぎ|前|開始|終了|開演|開場)"
        )
        _ja_time_pre = re.compile(r"(?:午前|午後|朝|昼|夕方|夜|深夜)$")
        if _ja_sports_cue.search(s):

            def _ja_score(m: re.Match[str]) -> str:
                a_s, b_s = m.group(1), m.group(2)
                a, b = int(a_s), int(b_s)
                # Leave zero-padded clock times (09:30) or explicitly time-marked HH:MM ("19:30に試合...") for _ja_time
                if (len(a_s) == 2 and a_s.startswith("0")) or (
                    len(b_s) == 2 and b_s.startswith("0")
                ):
                    return m.group(0)
                if (
                    len(b_s) == 2
                    and a <= 24
                    and b <= 59
                    and (
                        _ja_time_post.match(s[m.end() :])
                        or _ja_time_pre.search(s[: m.start()])
                    )
                ):
                    return m.group(0)
                a_w = "ゼロ" if a == 0 else _ja_int(a)
                b_w = "ゼロ" if b == 0 else _ja_int(b)
                return f"{a_w}対{b_w}"

            s = _record(
                trace,
                "ja:score",
                s,
                re.sub(r"(?<![\d:：])(\d{1,3})[:：](\d{1,3})(?![\d:：])", _ja_score, s),
            )

        # Clock times HH:MM (e.g. "7:45に" -> "七時四十五分に"; non-sports scores like 3:2 stay because MM requires 2 digits)
        def _ja_time(m: re.Match[str]) -> str:
            h, mi = int(m.group(1)), int(m.group(2))
            if h == 24 and mi != 0:
                return m.group(0)
            if _ja_ratio_cue.search(s) and not (
                _ja_time_post.match(s[m.end() :]) or _ja_time_pre.search(s[: m.start()])
            ):
                return m.group(0)
            h_w = "零" if h == 0 else _ja_int(h)
            if mi == 0:
                return f"{h_w}時"
            return f"{h_w}時{_ja_int(mi)}分"

        s = _record(
            trace,
            "ja:time",
            s,
            re.sub(
                r"(?<![\d:：])([01]?\d|2[0-4])[:：]([0-5]\d)(?![\d:：])", _ja_time, s
            ),
        )

        # Currency ¥84,500 -> 八万四千五百円, ¥240,000 -> 二十四万円; comma numbers 12,450人 -> 一万二千四百五十人
        def _ja_yen(m: re.Match[str]) -> str:
            n = int(m.group(1).replace(",", ""))
            return (_ja_int(n) if n < 10**12 else m.group(1).replace(",", "")) + "円"

        s = _record(trace, "ja:yen_thousands", s, _V2_YUAN_YEN_INTEGER.sub(_ja_yen, s))

        def _ja_th(m: re.Match[str]) -> str:
            n = int(m.group(0).replace(",", ""))
            return _ja_int(n) if n < 10**12 else m.group(0)

        s = _record(
            trace,
            "ja:thousands",
            s,
            re.sub(r"(?<![A-Za-z\d.,$€£¥￥])\d{1,3}(?:,\d{3})+(?![.,]\d)", _ja_th, s),
        )

    # 2. Decimals (strictly where evidenced: EU comma-decimals, zh decimal %)
    if lang in ("de", "fr", "es", "it", "pt"):
        speller = _INT_SPELL[lang]
        dec_w = _V2_DECIMAL_WORD[lang]

        def _eu_dec(m: re.Match[str]) -> str:
            ip, fp = m.group(1), m.group(2)
            # Never treat Latin-American comma-thousands (e.g. es "6,000", "11,000") as a decimal!
            if len(fp) == 3 and (fp == "000" or (lang == "es" and ip != "0")):
                return m.group(0)
            iv = int(ip)
            if iv >= 10**9:
                return m.group(0)
            int_w = speller(iv)
            # French 2-digit decimals without leading zero read as a two-digit number (27,86 -> vingt-sept virgule quatre-vingt-six)
            if lang == "fr" and len(fp) == 2 and not fp.startswith("0"):
                frac_w = _fr_int(int(fp))
            else:
                # Read fractional digits individually so repeated digits (99,95 -> neun fünf) never collapse to 99,5
                frac_w = _spell_digits(fp, lang)
            return f"{int_w} {dec_w} {frac_w}"

        s = _record(
            trace,
            f"{lang}:decimal",
            s,
            re.sub(r"(?<![\d.,$€£¥])(\d{1,6}),(\d{1,3})(?![\d.,])", _eu_dec, s),
        )
    elif lang == "zh":
        # Decimal percentages misread in zh stress & rl332 (4.25%, 89.9%)
        def _zh_pct(m: re.Match[str]) -> str:
            ip, fp = m.group(1), m.group(2)
            return f"百分之{_zh_int(int(ip))}点{_spell_digits(fp, 'zh')}"

        s = _record(
            trace,
            "zh:decimal_pct",
            s,
            re.sub(r"(?<!\d)(\d{1,4})\.(\d{1,3})\s*[%％]", _zh_pct, s),
        )

    return s


def _apply_inner_zero_code_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    if lang != "en":
        return text

    def _sub(m: re.Match[str]) -> str:
        cue, num = m.group(1), m.group(2)
        if cue.strip().lower().rstrip(".") == "no":
            if _V2_SPEECH_BEFORE_NO.search(text[: m.start()]):
                return m.group(0)
        if _V2_COUNT_NOUN_AFTER.match(text[m.end() :]):
            return m.group(0)
        return cue + _spell_digits(num, "en")

    return _record(
        trace, "en:code_inner_zero", text, _V2_INNER_ZERO_CODE.sub(_sub, text)
    )


def _apply_single_letter_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]]
) -> str:
    """Fix standalone single letters that ran away in stress v1 (de 'Z.' -> 'Zett.')."""
    if lang == "de":
        m = re.fullmatch(r"(\s*)Z(\.?)\s*", text)
        if m:
            return _record(
                trace, "de:single_letter", text, f"{m.group(1)}Zett{m.group(2)}"
            )
    return text


def normalize_v2(
    text: str, lang: str, trace: Optional[List[Tuple[str, str, str]]] = None
) -> str:
    """Conservative, evidence-backed Front End v2 text normalization (runs before utterance splitting).

    Pass ``trace=[]`` to record ``(rule_name, before, after)`` for auditing.
    ``bn`` and ``pa`` pass through byte-identical (no rules without human check).
    """
    if not text or lang in ("bn", "pa"):
        return text
    s = text
    s = _apply_single_letter_v2(s, lang, trace)
    if lang == "en":
        s = _apply_en_abbr_v2(s, trace)
    else:
        s = _apply_non_en_abbr_v2(s, lang, trace)
    s = _apply_phone_v2(s, lang, trace)
    s = _apply_inner_zero_code_v2(s, lang, trace)
    s = _apply_versions_v2(s, lang, trace)
    s = _apply_units_v2(s, lang, trace)
    s = _apply_fractions_v2(s, lang, trace)
    s = _apply_ranges_v2(s, lang, trace)
    s = _apply_thousands_and_decimals_v2(s, lang, trace)
    return s


# ------------------------------------------------------------------------------------------------ languages, splitting
SCRIPTS = [
    ("ja", re.compile(r"[぀-ヿ]")),
    ("ko", re.compile(r"[가-힯ᄀ-ᇿ]")),
    ("zh", HAN),
    ("hi", re.compile(r"[ऀ-ॣ०-ॿ]")),
    ("pa", re.compile(r"[਀-੿]")),
    ("bn", re.compile(r"[ঀ-৿]")),
    ("ur", re.compile(r"[ٹڈڑںےۓہھ]")),
    ("ar", re.compile(r"[؀-ۿ]")),
    ("ru", re.compile(r"[Ѐ-ӿ]")),
]
ABBREV = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "st",
    "prof",
    "sr",
    "jr",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "no",
    "fig",
    "vol",
    "mt",
    "approx",
}
SENT = re.compile(r".+?(?:[.!?…]+[\"'”’)\]]*(?=\s|$)|[。！？؟।॥]+[」』”’)）]*|$)", re.S)


def detect_language(text: str) -> str:
    """By script; Latin-script text counts as English (pass the language for de, fr, es, it, pt, id)."""
    for lang, rx in SCRIPTS:
        if rx.search(text):
            return lang
    return "en"


def _abbrev_end(s: str) -> bool:
    """A period that does not end a sentence: "Dr.", "J.", "e.g.", "U.S."."""
    if not s.endswith("."):
        return False
    w = s.rsplit(None, 1)[-1][:-1]
    return (
        (len(w) == 1 and w.isupper())
        or w.lower() in ABBREV
        or ("." in w and all(len(x) == 1 for x in w.split(".")))
    )


def sentences(text: str) -> List[str]:
    out: List[str] = []
    for m in SENT.finditer(text.strip()):
        s = m.group(0).strip()
        if s and out and _abbrev_end(out[-1]):
            out[-1] += " " + s
        elif s:
            out.append(s)
    return out


LATIN = re.compile(r"[A-Za-zÀ-ɏ]")


def sentence_language(s: str, ja: bool = False, ur: bool = False) -> Optional[str]:
    """One sentence's language: the script most of its letters are in (Latin = English), None without letters. Han is
    Japanese in a sentence with kana or when ``ja`` (the text has kana elsewhere), else Chinese; Arabic script is Urdu
    when ``ur`` (the text has letters only Urdu uses)."""
    sc = dict(SCRIPTS)
    n = {
        lang: len(sc[lang].findall(s)) for lang in ("ko", "hi", "pa", "bn", "ar", "ru")
    }
    kana = len(sc["ja"].findall(s))
    n["ja" if kana or ja else "zh"] = kana + len(HAN.findall(s))
    n["en"] = len(LATIN.findall(s))
    lang = max(n, key=n.get)
    if not n[lang]:
        return None
    return "ur" if lang == "ar" and ur else lang


def language_runs(text: str) -> List[Tuple[str, str]]:
    """Text read with language "auto" as (language, text) runs: each line split into sentences, each sentence in its
    own language (sentence_language), neighbours in the same language joined. A sentence without letters stays with
    the one before it. Text in one language is one run, as written."""
    sc = dict(SCRIPTS)
    ja, ur = bool(sc["ja"].search(text)), bool(sc["ur"].search(text))
    runs: List[list] = []
    lead: List[str] = []
    for line in text.splitlines():
        for s in sentences(line):
            lang = sentence_language(s, ja, ur)
            if lang is None and not runs:
                lead.append(s)
            elif runs and lang in (None, runs[-1][0]):
                runs[-1][1].append(s)
            else:
                runs.append([lang, lead + [s]])
                lead = []
    if len(runs) <= 1:
        return (
            [(runs[0][0] if runs else detect_language(text), text)]
            if text.strip()
            else []
        )
    return [(lang, ("" if lang in ("ja", "zh") else " ").join(p)) for lang, p in runs]


def _pieces(s: str, budget: int) -> List[str]:
    """A sentence longer than the budget, cut at clause punctuation, else between words."""
    if len(s) <= budget:
        return [s]
    parts = [
        p for p in re.split(r"(?<=[，、；：])\s*|(?<=[,;:])(?!\d)\s*", s) if p
    ]  # not in 5:13, 1,000
    if len(parts) == 1:
        words = s.split(" ") if " " in s else list(s)
        joiner = " " if " " in s else ""
        parts, cur = [], ""
        for w in words:
            if cur and len(cur) + len(w) + 1 > budget:
                parts.append(cur)
                cur = w
            else:
                cur = cur + joiner + w if cur else w
        return parts + ([cur] if cur else [])
    out = []
    for p in parts:
        out += _pieces(p, budget) if len(p) > budget else [p]
    return out


def split_utterances(
    text: str, chars_per_second: float, max_seconds: float = MAX_SECONDS
) -> List[str]:
    budget = max(20, int(chars_per_second * max_seconds))
    units = [p for s in sentences(text) for p in _pieces(s, budget)]
    out, cur = [], ""
    for u in units:
        sep = "" if re.match(r"[぀-ヿ㐀-鿿]", u) else " "
        if cur and len(cur) + len(sep) + len(u) > budget:
            out.append(cur)
            cur = u
        else:
            cur = cur + sep + u if cur else u
    return out + ([cur] if cur else [])


class FrontEnd:
    def __init__(self, cfg: Config, tok: Tokenizer):
        self.cfg, self.tok = cfg, tok
        self.en = EnglishLexicon(
            cfg.file("frontend", "en_lexicon.tsv"),
            cfg.file("frontend", "en_acronyms.txt"),
        )
        self.zh = ChineseSplit(cfg.file("frontend", "zh_rare_tokens.json"), tok)
        self._kana: Optional[Callable[[str], str]] = None

    def kana(self, text: str) -> str:
        if self._kana is None:
            try:
                import pyopenjtalk  # noqa: F401

                self._kana = to_kana
            except ImportError:
                warnings.warn(
                    "pyopenjtalk is not installed (pip install 'libra-tts[ja]'): Japanese is read as "
                    "written, with more kanji misreadings",
                    stacklevel=2,
                )
                self._kana = lambda s: s
        return self._kana(text)

    def utterances(self, text: str, lang: str) -> List[str]:
        """The text split into utterances, each as the model reads it."""
        cps = self.cfg.language(lang)["chars_per_second"]
        unknown = {t for t in TAG.findall(text) if t not in self.cfg.tags}
        if unknown:
            warnings.warn(
                f"tags the model was not trained on: {' '.join(sorted(unknown))} (known: "
                f"{' '.join(self.cfg.tags)})",
                stacklevel=3,
            )
        text = re.sub(
            r"(<[^<>]{1,40}>)(?=\S)", r"\1 ", text
        )  # a tag is a word of its own, as in training
        text = outside_tags(text, lambda s: normalize_v2(s, lang))
        if lang == "ar":
            text = outside_tags(text, arabic)
        out = []
        for u in split_utterances(
            " ".join(text.split()) if lang not in ("ja", "zh") else text.strip(), cps
        ):
            out.append(
                self.en.apply(u)
                if lang == "en"
                else self.kana(u) if lang == "ja" else u
            )
        return out

    def encode(self, utterance: str, lang: str) -> List[int]:
        ids = self.tok.encode(utterance)
        return self.zh(ids) if lang == "zh" else ids
