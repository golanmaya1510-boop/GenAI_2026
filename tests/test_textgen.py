"""Tests for the Text Generator: sampler, checks, pipeline, audit, schema."""

import csv
import json
from collections import Counter

import pytest

from numasr.normalizer import NumberNormalizer
from numasr.schema import TextRow, read_rows
from numasr.scope import SIZE_LABELS, size_group
from numasr.textgen.audit import (CRITERIA, make_audit_sheet, normalize_size,
                                  repair_audit_sheet, score_audit_sheet)
from numasr.textgen.checks import check_pair
from numasr.textgen.llm import LLMError, TemplateLLM
from numasr.textgen.pipeline import GenerationConfig, generate
from numasr.textgen.sampler import Target, take

NORM = NumberNormalizer()
T347 = Target(347, "100-999", "news", "m")


# Sampler -------------------------------------------------------------------- #
def test_sampler_is_reproducible_and_in_group():
    a, b = take("11-99", 50, seed=1), take("11-99", 50, seed=1)
    assert a == b
    assert all(size_group(t.number) == "11-99" for t in a)


def test_sampler_balances_small_group_and_styles():
    targets = take("2-10", 36, seed=3)
    assert set(Counter(t.number for t in targets).values()) == {4}   # 9 values x 4
    assert set(Counter(t.style for t in targets).values()) == {9}    # 4 styles x 9


# Checks --------------------------------------------------------------------- #
def ok(written, spoken, target=T347, seen=None):
    return check_pair(target, written, spoken, NORM, seen)


def test_valid_pair_passes():
    assert ok("בכנס השתתפו 347 אנשים מכל הארץ",
              "בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים מכל הארץ") == []


def test_prefix_pair_passes():
    t = Target(250, "100-999", "whatsapp", "m")
    assert ok("שלחנו את ההזמנה ל-250 אנשים אתמול",
              "שלחנו את ההזמנה למאתיים וחמישים אנשים אתמול", t) == []


@pytest.mark.parametrize("written, spoken, reason", [
    ("בכנס השתתפו 349 אנשים מכל הארץ",
     "בכנס השתתפו שלוש מאות ארבעים ותשעה אנשים מכל הארץ", "written_value"),
    ("בכנס השתתפו 347 אנשים מכל הארץ",
     "בכנס השתתפו אנשים רבים מכל הארץ", "spoken_value"),
    ("בכנס השתתפו 347 אנשים מכל הארץ",
     "בכנס השתתפו 347 אנשים מכל הארץ", "spoken_has_digits"),
    ("בכנס השתתפו 347 אנשים מכל הארץ",
     "בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים מכל העולם", "pair_differs"),
    ("בכנס השתתפו 347 אנשים ו-5 ילדים",
     "בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים וחמישה ילדים", "written_value"),
    ("השתתפו 347", "השתתפו שלוש מאות ארבעים ושבעה", "word_count"),
    ("העלות הייתה 347 שקלים לכל משתתף",
     "העלות הייתה שלוש מאות ארבעים ושבעה שקלים לכל משתתף", "out_of_scope_context"),
])
def test_bad_pairs_are_rejected(written, spoken, reason):
    assert reason in ok(written, spoken)


def test_commas_rejected():
    t = Target(1250, "1000-9999", "news", "m")
    reasons = ok("בעצרת השתתפו 1,250 אנשים לפי המשטרה",
                 "בעצרת השתתפו אלף מאתיים וחמישים אנשים לפי המשטרה", t)
    assert "written_digits_format" in reasons


def test_duplicate_rejected():
    w, s = "בכנס השתתפו 347 אנשים מכל הארץ", "בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים מכל הארץ"
    assert "duplicate" in ok(w, s, seen={w})


# Pipeline ------------------------------------------------------------------- #
def test_pipeline_offline_end_to_end(tmp_path):
    stats = generate(TemplateLLM(seed=0), GenerationConfig(out_dir=tmp_path, per_group=8))
    rows = read_rows(tmp_path / "text_manifest.jsonl", TextRow)
    assert len(rows) == 8 * len(SIZE_LABELS)
    for row in rows:
        row.validate()
        assert NORM.extract_values(row.written) == [row.number]
        assert NORM.extract_values(row.spoken) == [row.number]
    assert len({r.id for r in rows}) == len(rows)
    stats_file = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert set(stats_file["groups"]) == set(SIZE_LABELS)
    assert all(s.accepted == 8 for s in stats.values())


class FlakyLLM:
    """Fails with a wrong number first, then answers correctly."""

    name = "flaky"

    def __init__(self):
        self.inner, self.calls = TemplateLLM(seed=1), 0

    def generate(self, target, feedback=None):
        self.calls += 1
        if feedback is None:
            pair = self.inner.generate(target)
            return {"written": pair["written"], "spoken": "משפט בלי שום מספר בכלל כאן"}
        return self.inner.generate(target)


def test_pipeline_retries_with_feedback(tmp_path):
    stats = generate(FlakyLLM(), GenerationConfig(out_dir=tmp_path, per_group=3, groups=("11-99",)))
    assert stats["11-99"].accepted == 3
    assert stats["11-99"].accepted_after_retry == 3
    assert stats["11-99"].reasons["spoken_value"] == 3


class BrokenLLM:
    name = "broken"

    def generate(self, target, feedback=None):
        raise LLMError("always fails")


def test_pipeline_drops_after_two_retries(tmp_path):
    cfg = GenerationConfig(out_dir=tmp_path, per_group=2, groups=("2-10",), max_targets_factor=1)
    stats = generate(BrokenLLM(), cfg)
    assert stats["2-10"].dropped == 2 and stats["2-10"].llm_calls == 6   # 1 + 2 retries each
    drops = (tmp_path / "drops.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(drops) == 2 and len(json.loads(drops[0])["failures"]) == 3


def test_resume_appends(tmp_path):
    generate(TemplateLLM(0), GenerationConfig(out_dir=tmp_path, per_group=2, groups=("11-99",)))
    generate(TemplateLLM(5), GenerationConfig(out_dir=tmp_path, per_group=4, groups=("11-99",), resume=True))
    rows = read_rows(tmp_path / "text_manifest.jsonl", TextRow)
    assert len(rows) == 4 and len({r.id for r in rows}) == 4


# Importer (hand-written pairs) --------------------------------------------- #
GOOD = {"number": 347, "style": "news", "gender": "m", "target": "100-999#0", "attempt": 1,
        "written": "בכנס השתתפו 347 אנשים מכל הארץ",
        "spoken": "בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים מכל הארץ"}
WRONG = {"number": 12, "style": "whatsapp", "gender": "f", "target": "11-99#0", "attempt": 1,
         "written": "נשארו לי עוד 12 דקות ואני אצלך",
         "spoken": "נשארו לי עוד שלוש עשרה דקות ואני אצלך"}


def _write_raw(path, rows):
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write((json.dumps(r, ensure_ascii=False) if isinstance(r, dict) else r) + "\n")


def test_importer_accepts_and_rejects(tmp_path):
    from numasr.textgen.importer import import_raw

    raw = tmp_path / "raw.jsonl"
    _write_raw(raw, [GOOD, WRONG, {**GOOD, "number": 20000}, "{not json"])
    res = import_raw(raw, tmp_path / "out")
    assert (res.accepted, res.rejected) == (1, 3)

    rows = read_rows(tmp_path / "out" / "text_manifest.jsonl", TextRow)
    assert rows[0].id == "txt_00001" and rows[0].size == "100-999"
    assert rows[0].meta["llm"] == "claude-code-manual" and rows[0].meta["gender"] == "m"
    assert {"prompt_version", "normalizer_version"} <= set(rows[0].meta)

    drops = [json.loads(l) for l in (tmp_path / "out" / "drops.jsonl").read_text(encoding="utf-8").splitlines()]
    reasons = [d["reasons"] for d in drops]
    assert "spoken_value" in reasons[0]
    assert reasons[1] == ["out_of_scope_number"] and reasons[2] == ["bad_json"]

    stats = json.loads((tmp_path / "out" / "stats.json").read_text(encoding="utf-8"))
    assert stats["groups"]["100-999"]["accepted"] == 1
    assert stats["groups"]["11-99"]["rejected_attempts"] == 1


def test_importer_resumes_without_reprocessing(tmp_path):
    from numasr.textgen.importer import import_raw

    raw, out = tmp_path / "raw.jsonl", tmp_path / "out"
    _write_raw(raw, [GOOD])
    import_raw(raw, out)
    # Second batch appended to the same raw file; also a duplicate sentence.
    fixed = {**WRONG, "attempt": 2, "colloquial": True,
             "spoken": "נשארו לי עוד שתים עשרה דקות ואני אצלך"}
    _write_raw(raw, [fixed, {**GOOD, "target": "100-999#1"}])
    res = import_raw(raw, out)
    assert res.skipped_already_imported == 1
    assert (res.accepted, res.rejected) == (1, 1)                 # duplicate rejected
    rows = read_rows(out / "text_manifest.jsonl", TextRow)
    assert [r.id for r in rows] == ["txt_00001", "txt_00002"]
    assert rows[1].meta["attempt"] == 2 and rows[1].meta["colloquial"] is True
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["groups"]["11-99"]["accepted_after_retry"] == 1
    assert "duplicate" in stats["groups"]["100-999"]["failure_reasons"]


def test_importer_counts_dropped_targets(tmp_path):
    from numasr.textgen.importer import import_raw

    raw = tmp_path / "raw.jsonl"
    # three distinct failed attempts for the same target -> one dropped target
    _write_raw(raw, [{**WRONG, "attempt": a, "spoken": WRONG["spoken"] + "!" * a} for a in (1, 2, 3)])
    import_raw(raw, tmp_path / "out")
    stats = json.loads((tmp_path / "out" / "stats.json").read_text(encoding="utf-8"))
    assert stats["groups"]["11-99"]["dropped_targets"] == 1


def test_cli_import(tmp_path, capsys):
    from numasr.textgen.__main__ import main

    raw = tmp_path / "raw.jsonl"
    _write_raw(raw, [GOOD])
    assert main(["import", str(raw), "--out", str(tmp_path / "out")]) == 0
    assert "accepted=1" in capsys.readouterr().out


# Audit ---------------------------------------------------------------------- #
def test_audit_sheet_roundtrip(tmp_path):
    generate(TemplateLLM(0), GenerationConfig(out_dir=tmp_path, per_group=5))
    sheet = tmp_path / "audit.csv"
    assert make_audit_sheet(tmp_path / "text_manifest.jsonl", sheet, n=20) == 20
    with sheet.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for i, r in enumerate(rows):
        for c in CRITERIA:
            r[c] = "0" if (i == 0 and c == "ok_natural") else "1"
    with sheet.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = score_audit_sheet(sheet)
    assert result["correct"] == 19 and result["passed"] is True   # 19/20 = 95%
    assert sum(g["audited"] for g in result["per_size"].values()) == 20


@pytest.mark.parametrize("excel_value, label", [
    ("02-Oct", "2-10"), ("Oct-02", "2-10"), ("2-Oct", "2-10"), ("02/10/2026", "2-10"),
    ("Nov-99", "11-99"), ("99-Nov", "11-99"), ("01/11/1999", "11-99"), ("1999-11-01", "11-99"),
    ("2-10", "2-10"), ("100-999", "100-999"), ("1000-9999", "1000-9999"), ("weird", "weird"),
])
def test_normalize_size_undoes_excel_dates(excel_value, label):
    assert normalize_size(excel_value) == label


def test_repair_audit_sheet(tmp_path):
    sheet = tmp_path / "audit.csv"
    with sheet.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "size", "written"])
        w.writerows([["a", "02-Oct", "x"], ["b", "Nov-99", "y"], ["c", "100-999", "z"]])
    assert repair_audit_sheet(sheet) == 2
    with sheet.open(encoding="utf-8-sig", newline="") as fh:
        assert [r["size"] for r in csv.DictReader(fh)] == ["2-10", "11-99", "100-999"]
    assert repair_audit_sheet(sheet) == 0
