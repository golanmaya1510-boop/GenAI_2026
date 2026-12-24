# Member 1 (Maya): Text, Labels and Number Normalizer

## What this part delivers

| Deliverable | Where |
|---|---|
| Shared normalizer (versioned, documented, tested) | `numasr/normalizer/`, `docs/NORMALIZER_API.md` |
| Text generator | `numasr/textgen/` |
| 2,000 checked rows (500 per size group) | `data/text/text_manifest.jsonl` (after a real run) |
| Drop log and statistics | `data/text/drops.jsonl`, `data/text/stats.json` |
| Manual audit (100 rows, at least 95 correct) | `data/text/audit.csv` |
| Shared scope and schema used by every member | `numasr/scope.py`, `numasr/schema.py` |

## Pipeline

```
sampler.py          prompts.py + llm.py            checks.py                 pipeline.py
(code picks    ->   (Claude writes the      ->    (normalizer + num2words  ->  accepted: text_manifest.jsonl
 number, style,      written/spoken pair)          + format/scope/dup)          failed x3: drops.jsonl
 gender)                  ^                               |
                          +---- retry with feedback ------+  (up to 2 retries)
```

The checks on each pair, in the order they run:

1. **Format.** The written sentence has 5 to 20 words and contains only Hebrew letters and digits, with no niqqud or Latin letters. It has no %, ₪, clock times or decimals, and the digits are written without commas.
2. **Written value.** The normalizer finds exactly one number in the written sentence, equal to the target.
3. **Spoken value.** The spoken sentence has no digits, and the normalizer finds exactly one number in it, equal to the target.
4. **num2words.** The spoken sentence contains an independent verbalization of the number.
5. **Same sentence.** Both sentences give the same normalized text, so they differ only in the number.
6. **Context.** The number does not sit next to money, percent, date or time words.
7. **Duplicates.** The written sentence has not been generated before.

## How to run

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[llm,dev]"
pytest                                              # about 20 s, includes a sweep of every value 2-9,999

# Offline demo: no API key needed
python -m numasr.textgen generate --llm template --per-group 10 --out data/text_demo

# Real run (about 2,000 to 2,500 Claude calls)
ant auth login            # or set ANTHROPIC_API_KEY
python -m numasr.textgen generate --llm claude --out data/text
python -m numasr.textgen generate --llm claude --out data/text --resume    # after an interruption

# Audit
python -m numasr.textgen audit-sheet data/text/text_manifest.jsonl data/text/audit.csv
#   fill the ok_* columns with 1 or 0 in Excel, then:
python -m numasr.textgen audit-score data/text/audit.csv
```

## Hand-written dataset (`import`)

The text dataset can also be written outside the code, so no API call is needed. The process:

1. Take the targets from `iter_targets(group, 2026)`.
2. Write each pair into `data/claude_raw.jsonl`.
3. Run `python -m numasr.textgen import data/claude_raw.jsonl --out data/text`.

The import is re-runnable. Lines that were already imported are skipped, and IDs continue from the existing manifest.

**Number gender decision (Maya, 2026-12-23):**
- News, call center and lecture use prescriptively correct gender.
- WhatsApp may also use the everyday form people actually say. For example, a feminine number with a masculine noun: "מאה ותשע עשרה לייקים".
- Such rows carry `meta.colloquial = true`, and the audit sheet shows them in a `colloquial` column.
- To confirm with the team: this goes beyond the spec's "correct gender" wording.

**Dataset review results (Maya, 2026-12-23):**
- 100-row audit sheet: `data/text/audit.csv`.
- Gender, construct state and scope: 100/100 correct.
- Natural wording: 93/100; the failures are about meaning, not numbers. That is below the spec's 95/100.
- The 7 failing rows were fixed (`meta.edited`) and reviewed again. The audit now scores 100/100.
- Caveat: the second review covered only the 7 fixed rows, not a new random sample.
- `audit-score` fixes Excel's date versions of the size labels ("02-Oct" becomes "2-10") and reports a score per group.
- Wording change: "מהגרים" was replaced with "שוהים בלתי חוקיים" in 8 rows. Those rows carry `meta.edited`.

**Note for Member 2 (speech): pronouncing 8.**
- "שמונה" is written the same in both genders but pronounced differently.
- Feminine is *shmone*, e.g. "שמונה עובדות".
- Masculine is *shmona*, e.g. "שמונה חיילים".
- The same applies inside compound numbers, e.g. "עשרים ושמונה".
- Use the row's `meta.gender` to choose the reading, for example with vowel marks or a pronunciation hint.
- Exception: rows with `meta.colloquial = true` use the feminine form, so read *shmone* even though the noun is masculine. Check the audio for it during filtering.
- Without this, TTS may produce the wrong form, and the audio won't match the gender of the text.

## Placeholders and open decisions for the team

- **[LLM model]**: the default is `claude-opus-5-5` at low effort. Change it with `--model`. Confirm the budget with the team before the full run.
- **[Number format in training transcripts]**: the spec requires the team to agree on this (Stage 1). This code writes digits without commas and joins prefixes with a hyphen ("ל-250"). Member 3 must confirm that the ivrit.ai training transcripts use the same convention, or that the convention is mapped consistently.
- **[200 real labeled sentences]**: put them in `tests/data/real_transcripts_200.jsonl` (`{"text":…, "numbers":[…]}`). The test runs automatically once the file exists.
- **[NeMo ITN comparison]**: optional. See `docs/NORMALIZER_API.md`.
