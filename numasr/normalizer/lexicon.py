"""Hebrew number vocabulary used by the normalizer.

Every entry maps a *bare* word (no prefix letters) to (value, kind).
To add a spelling variant, add one line here - the parser needs no change.

Kinds
-----
unit        1-9            (אחד, שלוש, שלושה, שלושת, ...)
ten         10             (עשר, עשרה, עשרת)
tens        20-90          (עשרים ... תשעים)
hundred     100 / 200      (מאה, מאתיים)
thousand    1000 / 2000    (אלף, אלפיים)
mult100     "מאות"         multiplies the unit before it  (שלוש מאות = 300)
mult1000    "אלפים/אלפי"   multiplies the unit before it  (שלושת אלפים = 3000)
teen_only   "שנים"         is 2 ONLY inside "שנים עשר" (alone it means "years")
"""

from __future__ import annotations

# Hebrew one-letter prefixes that can be glued to a word: ו ה ב כ ל מ ש
# (e.g. "ולשלושה" = ו + ל + שלושה). Up to three may stack.
PREFIX_LETTERS = frozenset("והבכלמש")
MAX_PREFIX_LEN = 3
# Prefixes stack only in this order: ו, then ש or כש, then ONE of ב/ל/כ/מ, then ה.
# Two prepositions never stack, so "לבשתי" (I wore) is not ל + ב + שתי (v1.1.0).
PREFIX_PATTERN = r"ו?(?:כש|ש)?[בלכמ]?ה?"

UNIT, TEN, TENS, HUNDRED, THOUSAND = "unit", "ten", "tens", "hundred", "thousand"
MULT100, MULT1000, TEEN_ONLY = "mult100", "mult1000", "teen_only"

_UNITS: dict[int, tuple[str, ...]] = {
    # value: feminine abs., masculine abs., construct forms, spelling variants
    1: ("אחת", "אחד"),
    2: ("שתיים", "שתים", "שניים", "שתי", "שני"),
    3: ("שלוש", "שלושה", "שלושת", "שלש", "שלשה", "שלשת"),
    4: ("ארבע", "ארבעה", "ארבעת"),
    5: ("חמש", "חמישה", "חמשה", "חמשת", "חמישת"),
    6: ("שש", "שישה", "ששה", "ששת", "שישת"),
    7: ("שבע", "שבעה", "שבעת"),
    8: ("שמונה", "שמונת", "שמנה"),
    9: ("תשע", "תשעה", "תשעת"),
}
_TENS: dict[int, tuple[str, ...]] = {
    20: ("עשרים",),
    30: ("שלושים", "שלשים"),
    40: ("ארבעים",),
    50: ("חמישים", "חמשים"),
    60: ("שישים", "ששים"),
    70: ("שבעים",),
    80: ("שמונים",),
    90: ("תשעים",),
}

LEXICON: dict[str, tuple[int, str]] = {}
for _value, _words in _UNITS.items():
    for _w in _words:
        LEXICON[_w] = (_value, UNIT)
for _value, _words in _TENS.items():
    for _w in _words:
        LEXICON[_w] = (_value, TENS)
LEXICON.update({
    "עשר": (10, TEN), "עשרה": (10, TEN), "עשרת": (10, TEN),
    "מאה": (100, HUNDRED), "מאת": (100, HUNDRED),
    "מאתיים": (200, HUNDRED), "מאתים": (200, HUNDRED),
    "אלף": (1000, THOUSAND), "אלפיים": (2000, THOUSAND), "אלפים": (1000, MULT1000),
    "אלפי": (1000, MULT1000),
    "מאות": (100, MULT100),
    "שנים": (2, TEEN_ONLY),
})
# NOTE: "אלפים"/"אלפי" ("thousands of") and "מאות" ("hundreds of") are only
# multipliers - alone they are never a number ("אלפי אנשים" has no value).

# Words that turn a preceding unit into a teen: "שלוש עשרה" = 13.
TEEN_SUFFIXES = frozenset({"עשר", "עשרה"})

# Context exclusions: (previous bare word | None, bare word, next bare word | None).
# A rule matches when every non-None part matches. Matched words are ignored.
EXCLUSIONS: tuple[tuple[str | None, str, str | None], ...] = (
    ("באר", "שבע", None),     # Be'er Sheva (city)
    ("יום", "שני", None),     # Monday
    ("יום", "שלישי", None),   # (kept for completeness; ordinal, not in lexicon)
    (None, "שש", "בש"),       # backgammon
    (None, "אלף", "בית"),     # the alphabet
)

# Construct forms that are ALSO ordinary words. They count as numbers only
# right before a definite noun: "מאת האנשים" = 100, but "ספר מאת דוד" = "by".
CONSTRUCT_NEEDS_DEFINITE = frozenset({"מאת"})

# Prefixes that make "שני"/"שתי" an ordinal ("השני" = the second).
ORDINAL_PREFIX_LETTER = "ה"
ORDINAL_AMBIGUOUS = frozenset({"שני", "שתי"})

# Symbols next to digits that mark a non-counting number (money, percent).
NON_COUNTING_MARKS = frozenset("%₪$€£")
