"""Independent number -> Hebrew words, via the `num2words` library.

The spec asks for num2words as an *independent* verbalization/checking aid:
it is written by other people than our normalizer, so agreement between the
two is real evidence. We use it (a) to give the LLM the exact spoken form as
a hint and (b) to check that the LLM's spoken sentence contains a correct
verbalization of the number.
"""

from __future__ import annotations

from functools import lru_cache

try:
    from num2words import num2words as _num2words
except ImportError:  # pragma: no cover - reported clearly at call time
    _num2words = None


def _n2w(value: int, gender: str, construct: bool) -> str:
    if _num2words is None:
        raise ImportError("num2words is required: pip install num2words")
    return _num2words(value, lang="he", gender=gender, construct=construct)


@lru_cache(maxsize=None)
def spoken_forms(value: int) -> frozenset[str]:
    """Every accepted spelling of `value`: both genders, absolute + construct.

    "שלושת אלפי" (construct of thousands) is excluded - it only occurs before
    a definite noun and the LLM is told not to use it.
    """
    forms = {
        _n2w(value, gender, construct)
        for gender in ("m", "f")
        for construct in (False, True)
    }
    # Common spelling variants (Academy full spelling vs. older forms).
    forms |= {f.replace("שתים", "שתיים") for f in forms}
    return frozenset(f for f in forms if not f.endswith("אלפי"))


def preferred_form(value: int, gender: str) -> str:
    """The form a native speaker would say before an indefinite noun.

    2 takes the construct state before a noun (שני ילדים / שתי בנות);
    every other value uses the absolute form (שלושה ילדים / שלוש בנות).
    """
    return _n2w(value, gender, construct=(value == 2))
