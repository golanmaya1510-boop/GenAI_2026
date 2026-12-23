"""Manual audit helpers (spec: audit 100 random accepted sentences; >=95 must
be correct for gender, construct form, naturalness and scope).

    1. make_audit_sheet()  -> audit.csv  (open in Excel / Google Sheets)
    2. a human fills the four ok_* columns with 1 (correct) or 0 (wrong)
    3. score_audit_sheet() -> pass/fail summary for the report
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from numasr.schema import iter_jsonl

CRITERIA = ("ok_gender", "ok_construct", "ok_natural", "ok_scope")
PASS_THRESHOLD = 95  # of 100


def make_audit_sheet(manifest: str | Path, out_csv: str | Path, n: int = 100, seed: int = 7) -> int:
    """Write `n` random rows to a CSV with empty review columns."""
    rows = list(iter_jsonl(manifest))
    sample = random.Random(seed).sample(rows, min(n, len(rows)))
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel shows Hebrew correctly.
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        # "colloquial" = 1 marks a deliberate everyday number form (e.g. feminine
        # number with a masculine noun in WhatsApp); judge ok_gender as "natural".
        writer.writerow(["id", "number", "size", "style", "colloquial", "written", "spoken",
                         *CRITERIA, "notes"])
        for r in sample:
            colloquial = int(bool(r.get("meta", {}).get("colloquial")))
            writer.writerow([r["id"], r["number"], r["size"], r["style"], colloquial,
                             r["written"], r["spoken"], *[""] * len(CRITERIA), ""])
    return len(sample)


def score_audit_sheet(csv_path: str | Path) -> dict:
    """A row is correct only if all four criteria are 1."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    missing = [r["id"] for r in rows if any(r[c].strip() == "" for c in CRITERIA)]
    if missing:
        raise ValueError(f"{len(missing)} rows not reviewed yet, e.g. {missing[:3]}")
    correct = sum(all(r[c].strip() == "1" for c in CRITERIA) for r in rows)
    per_criterion = {c: sum(r[c].strip() == "1" for r in rows) for c in CRITERIA}
    needed = PASS_THRESHOLD * len(rows) / 100
    return {"audited": len(rows), "correct": correct, "per_criterion": per_criterion,
            "passed": correct >= needed}
