# Shared Number Normalizer: API contract (v1.0.0)

Owner: Member 1 (Maya). Users: Member 1 checks text pairs, Member 2 validates synthetic clips, and Member 4 scores NumER.

## Import

```python
from numasr.normalizer import normalize, extract_values, NumberNormalizer, NORMALIZER_VERSION
```

## Functions

| Call | Returns |
|---|---|
| `normalize(text)` | `NormalizationResult` |
| `extract_values(text)` | `list[int]`: in-scope values in text order |
| `NumberNormalizer(min_value=2, max_value=9999)` | an instance with its own scope, offering `.normalize()` and `.extract_values()` |

`NormalizationResult` fields:

| Field | Meaning |
|---|---|
| `values` | ordered **in-scope** values (2 to 9,999) |
| `text` | input with every recognized number rewritten as digits; prefixes are kept with a hyphen (`לשלוש` becomes `ל-3`) |
| `spans` | one `NumberSpan(value, surface, prefix, in_scope, from_digits)` per recognized number, out-of-scope numbers included |
| `version` | normalizer version string |

## Behaviour

| Input | `values` | `text` |
|---|---|---|
| שלחנו ל-250 אנשים | [250] | שלחנו ל-250 אנשים |
| 3 אלפים תושבים | [3000] | 3000 תושבים |
| ארבע חמש דקות | [4, 5] | 4 5 דקות |
| אף אחד לא הגיע | [] | (unchanged) |
| שלושת אלפים ארבע מאות חמישים ושש | [3456] | 3456 |
| גרים בבאר שבע, ביום שני | [] | (unchanged) |
| 15% / ₪200 / 10:30 / 2.5 / 050… | [] | (unchanged) |
| עשרת אלפים איש | [] (out of scope) | 10000 איש |

It supports:

- digits, words and mixed forms ("3 אלפים")
- masculine, feminine and construct forms
- up to three joined prefixes (ו ה ב כ ל מ ש)
- hyphens and the Hebrew maqaf
- niqqud, which is stripped
- common spelling variants (שלש, ששים, חמשה…)

Punctuation always separates two numbers.

## Rules from the spec

- "אחד"/"אחת" count only inside a larger number.
- Non-numeric uses are excluded by context rules in `numasr/normalizer/lexicon.py` (`EXCLUSIONS`).
- The normalizer never receives the expected label, so it cannot guess.

## Versioning

- MAJOR: a behaviour change that can change scores.
- MINOR: a new rule that fixes failures.
- PATCH: a refactor that does not change behaviour.

Freeze the version before scoring. If it changes, re-score **every** model.

## Known limitations (v1.0.0)

- Words that are also numbers can be misread in rare contexts, for example "שמונה" (the verb "was appointed"), "במאה ה-20" (the century) and the name "שני". The 200 real labeled sentences will show how often this happens. File: `tests/data/real_transcripts_200.jsonl`, which is **[to be created]**.
- The normalizer does not decide whether a number is money, a date or a time when that is written in words. That check belongs to the text generator (`numasr/textgen/checks.py`).
- The spec suggested starting from NeMo Hebrew ITN. **[Placeholder]** NeMo is heavy and hard to install on Windows. v1.0.0 is a standalone rule engine. Another option is to compare it with NeMo on the 200 real sentences and add rules only where NeMo does better.
