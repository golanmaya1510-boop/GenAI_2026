"""Automatic checks for one generated (written, spoken) pair.

Every check returns a short machine-readable reason code; an empty list means
the pair is accepted. Reason codes are logged and counted in the drop stats,
so the report can say *why* sentences were rejected.
"""

from __future__ import annotations

import re

from numasr.normalizer import NumberNormalizer
from numasr.textgen.sampler import Target
from numasr.textgen.verbalize import spoken_forms

MIN_WORDS, MAX_WORDS = 5, 20

# Words around a number that signal an out-of-scope category (money, percent,
# dates, clock times, phone/ID). Bare forms; prefixes are stripped before lookup.
FORBIDDEN_AFTER = frozenset({
    "אחוז", "אחוזים", "שקל", "שקלים", 'ש"ח', "ש״ח", "דולר", "דולרים", "יורו",
    "אגורות", "אגורה", "בבוקר", "בערב", "בצהריים", "בלילה",
})
FORBIDDEN_BEFORE = frozenset({
    "שנת", "בשנת", "משנת", "שעה", "בשעה", "השעה", "טלפון", "מספר", "עמוד", "גרסה",
    "תעודת", "פרק", "כיתה",
})
_PREFIXES = frozenset("והבכלמש")
_SYMBOLS = re.compile(r"[%₪$€£]|\d[.,:/]\d")       # money, percent, decimals, times, dates
_HEBREW_OR_DIGIT = re.compile(r"[א-ת0-9]")
_NIQQUD_OR_LATIN = re.compile(r"[֑-ׇA-Za-z]")


def _matches(word: str, vocab: frozenset[str]) -> bool:
    """True if `word`, with up to 3 prefix letters removed, is in `vocab`."""
    word = word.strip(".,!?;:()\"'-")
    for k in range(0, 4):
        if word[k:] in vocab:
            return True
        if k < len(word) and word[k] not in _PREFIXES:
            break
    return False


def _words(text: str) -> list[str]:
    return [w for w in text.split() if _HEBREW_OR_DIGIT.search(w)]


def _context_ok(text: str, span_surface: str) -> bool:
    """False if the number sits next to a money/percent/date/time word."""
    words = text.split()
    parts = span_surface.split()
    first, last = parts[0].strip(".,!?;:"), parts[-1].strip(".,!?;:")
    for i, w in enumerate(words):
        w = w.strip(".,!?;:")
        if w == first and i > 0 and _matches(words[i - 1], FORBIDDEN_BEFORE):
            return False
        if w == last and i + 1 < len(words) and _matches(words[i + 1], FORBIDDEN_AFTER):
            return False
    return True


def check_pair(
    target: Target,
    written: str,
    spoken: str,
    normalizer: NumberNormalizer,
    seen: set[str] | None = None,
    require_num2words: bool = True,
) -> list[str]:
    """Return a list of failure reasons (empty list = accepted).

    Checks, in order:
      format      non-empty, 5-20 words, Hebrew only, no niqqud/Latin,
                  no %, ₪, clock times, decimals; digits with no commas
      written     normalizer finds exactly one number = target value
      spoken      no digits; normalizer finds exactly one number = target value
      num2words   spoken text contains an independent verbalization of it
      same_text   the two sentences are identical after normalization
      context     not next to money/percent/date/time words
      duplicate   written sentence not generated before
    """
    reasons: list[str] = []
    n = target.number

    # --- format ----------------------------------------------------------- #
    if not written.strip() or not spoken.strip():
        return ["empty"]
    if not MIN_WORDS <= len(_words(written)) <= MAX_WORDS:
        reasons.append("word_count")
    if _NIQQUD_OR_LATIN.search(written + spoken):
        reasons.append("non_hebrew_chars")
    if _SYMBOLS.search(written) or _SYMBOLS.search(spoken):
        reasons.append("forbidden_symbol")
    if not re.search(rf"(?<![\d,]){n}(?![\d,])", written):
        reasons.append("written_digits_format")

    # --- numeric checks with the shared normalizer ------------------------ #
    w = normalizer.normalize(written)
    s = normalizer.normalize(spoken)
    if [sp.value for sp in w.spans] != [n]:
        reasons.append("written_value")
    if re.search(r"\d", spoken):
        reasons.append("spoken_has_digits")
    if [sp.value for sp in s.spans] != [n]:
        reasons.append("spoken_value")
    if require_num2words and not any(form in spoken for form in spoken_forms(n)):
        reasons.append("num2words_mismatch")
    if w.text != s.text:
        reasons.append("pair_differs")
    if w.spans and not _context_ok(written, w.spans[0].surface):
        reasons.append("out_of_scope_context")

    # --- duplicates ------------------------------------------------------- #
    key = " ".join(written.split())
    if seen is not None and key in seen:
        reasons.append("duplicate")
    return reasons
