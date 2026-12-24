"""Tests for the shared Number Normalizer.

Three layers, as the spec requires:
  1. the spec's own examples,
  2. edge cases (prefixes, hyphens, exclusions, spelling variants, scope),
  3. an independent sweep: every value 2-9,999 in both genders (num2words).
The 200 manually labeled real sentences are a data file that does not exist
yet - see test_real_transcripts at the bottom.
"""

from pathlib import Path

import pytest

from numasr.normalizer import NORMALIZER_VERSION, NumberNormalizer, extract_values, normalize


# 1. Spec examples ----------------------------------------------------------- #
@pytest.mark.parametrize("text, expected", [
    ("שלחנו ל-250 אנשים", [250]),
    ("3 אלפים תושבים", [3000]),
    ("ארבע חמש דקות", [4, 5]),
    ("אף אחד לא הגיע", []),
])
def test_spec_examples(text, expected):
    assert extract_values(text) == expected


# 2. Edge cases -------------------------------------------------------------- #
@pytest.mark.parametrize("text, expected", [
    # word forms, genders, construct state
    ("בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים", [347]),
    ("שני ילדים ושתי בנות", [2, 2]),
    ("שלושת אלפים ארבע מאות חמישים ושש", [3456]),
    ("שלושת אלפי הדונמים", [3000]),
    ("אלף תשע מאות שמונים וארבעה", [1984]),
    ("מאה ואחת", [101]),
    ("עשרים ואחד ימים", [21]),
    ("קנינו שתים עשרה עגבניות ושלושה עשר מלפפונים", [12, 13]),
    ("שנים עשר חודשים", [12]),
    ("אלף ומאתיים", [1200]),
    ("אלפיים וחמש מאות", [2500]),
    # prefixes and hyphens
    ("ולשלושה חברים", [3]),
    ("מהמאה ועשרים", [120]),
    ("עשרים-ושלוש", [23]),
    ("עשרים־ושלוש", [23]),        # Hebrew maqaf
    ("ב-1,000 מקומות", [1000]),
    # mixed digit + word
    ("5 אלף איש", [5000]),
    ("3 מאות", [300]),
    # spelling variants
    ("שלש מאות וששים", [360]),
    ("חמשה ילדים", [5]),
    # separate numbers
    ("עשרים שלושים איש", [20, 30]),
    ("ארבע, חמש", [4, 5]),
    ("3-4 ימים", [3, 4]),
    # exclusions / non-numbers
    ("גרים בבאר שבע", []),
    ("נפגשנו ביום שני", []),
    ("הילד השני", []),
    ("אחד הדברים", []),
    ("שלוש שנים", [3]),            # "שנים" = years, not 2
    ("אלפי אנשים הפגינו", []),      # "thousands of" is not a number
    ("לומדים את האלף בית", []),
    ("מאת הנוסעים", [100]),
    ("ספר מאת דוד", []),            # "מאת" = "by"
    # out of scope / non-counting
    ("15% מהם", []),
    ("עלה ₪200", []),
    ("בשעה 10:30", []),
    ("2.5 קילו", []),
    ("התקשר ל-0501234567", []),
    ("רק 1 נשאר", []),             # recognized but below scope
    ("עשרת אלפים איש", []),         # 10,000 is above scope
])
def test_edge_cases(text, expected):
    assert extract_values(text) == expected


# v1.1.0: prefixes stack only in Hebrew order (ו, ש/כש, one of בלכמ, ה) ------- #
@pytest.mark.parametrize("text, expected", [
    ("שמלות שעוד לא לבשתי", []),        # לבשתי = "I wore", not ל + ב + שתי
    ("יש לי 18 שמלות שעוד לא לבשתי", [18]),
    ("חילקנו לשתי קבוצות", [2]),         # ל + שתי
    ("עבדנו בשתי משמרות", [2]),          # ב + שתי
    ("ובשלושה מקרים", [3]),              # ו + ב
    ("כשחמישה ילדים הגיעו", [5]),        # כש
    ("וכשחמישה ילדים הגיעו", [5]),       # ו + כש
    ("מהשלושה שנבחרו", [3]),             # מ + ה
    ("שבשלושה מקרים", [3]),              # ש + ב
    ("וב-250 מקומות", [250]),            # hyphenated prefix stack
])
def test_prefix_order(text, expected):
    assert extract_values(text) == expected


def test_normalized_text_keeps_prefixes_and_punctuation():
    r = normalize("שלחנו לשלוש מאות ארבעים ושבעה אנשים, ו-2 ילדים.")
    assert r.text == "שלחנו ל-347 אנשים, ו-2 ילדים."
    assert r.values == [347, 2]


def test_written_and_spoken_normalize_to_same_text():
    written = "שלחנו ל-250 אנשים"
    spoken = "שלחנו למאתיים וחמישים אנשים"
    assert normalize(written).text == normalize(spoken).text


def test_out_of_scope_numbers_still_converted_in_text():
    r = normalize("עשרת אלפים איש")
    assert r.values == []
    assert r.text == "10000 איש"
    assert r.spans[0].in_scope is False


def test_custom_scope():
    assert NumberNormalizer(min_value=1, max_value=100_000).extract_values("עשרת אלפים") == [10000]


def test_result_carries_version():
    assert normalize("שלוש").version == NORMALIZER_VERSION


# 3. Independent sweep with num2words --------------------------------------- #
num2words = pytest.importorskip("num2words").num2words


@pytest.mark.parametrize("gender", ["m", "f"])
def test_num2words_every_value(gender):
    failures = []
    for n in range(2, 10_000):
        for construct in (False, True):
            words = num2words(n, lang="he", gender=gender, construct=construct)
            # Construct forms only occur before a (definite) noun.
            texts = ((f"{words} האנשים", f"ו{words} האנשים") if construct
                     else (words, f"ו{words}", f"{words} אנשים"))
            for text in texts:
                if extract_values(text) != [n]:
                    failures.append((n, construct, text, extract_values(text)))
        if extract_values(str(n)) != [n]:
            failures.append((n, "digits", str(n), extract_values(str(n))))
    assert not failures, f"{len(failures)} failures, first: {failures[:5]}"


# 4. Real transcripts (placeholder until the labeled file exists) ----------- #
REAL_SET = Path(__file__).parent / "data" / "real_transcripts_200.jsonl"


@pytest.mark.skipif(not REAL_SET.exists(), reason="[200 manually labeled sentences not added yet]")
def test_real_transcripts():
    """Each line: {"text": "...", "numbers": [..]}. Target: >= 196/200 correct."""
    import json

    rows = [json.loads(l) for l in REAL_SET.read_text(encoding="utf-8").splitlines() if l.strip()]
    correct = sum(extract_values(r["text"]) == r["numbers"] for r in rows)
    assert correct >= 0.98 * len(rows), f"{correct}/{len(rows)} correct"
