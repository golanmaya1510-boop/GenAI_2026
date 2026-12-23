"""Manual audit helpers (spec: audit 100 random accepted sentences; >=95 must
be correct for gender, construct form, naturalness and scope).

    1. make_audit_sheet()  -> audit.csv  (open in Excel / Google Sheets)
    2. a human fills the four ok_* columns with 1 (correct) or 0 (wrong)
    3. score_audit_sheet() -> pass/fail summary for the report
"""

from __future__ import annotations

import csv
import random
import re
from itertools import permutations
from pathlib import Path

from numasr.schema import iter_jsonl
from numasr.scope import SIZE_LABELS

CRITERIA = ("ok_gender", "ok_construct", "ok_natural", "ok_scope")
PASS_THRESHOLD = 95  # of 100

_MONTHS = {m: i for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}


def normalize_size(value: str) -> str:
    """Undo Excel turning size labels into dates when it saves the sheet.

    Excel reads "2-10" as 2 October and "11-99" as November 1999, then saves them
    as e.g. "02-Oct", "Oct-02", "Nov-99" or "02/10/2026". This maps such values
    back to the canonical label. Valid labels and unknown values come back unchanged.
    """
    value = value.strip()
    if value in SIZE_LABELS:
        return value
    tokens = re.findall(r"[A-Za-z]+|\d+", value)
    nums = []
    for tok in tokens:
        if tok.isdigit():
            nums.append(int(tok) % 100 if len(tok) == 4 else int(tok))  # 1999 -> 99
        elif tok[:3].lower() in _MONTHS:
            nums.append(_MONTHS[tok[:3].lower()])
    for a, b in permutations(nums, 2):
        if f"{a}-{b}" in SIZE_LABELS:
            return f"{a}-{b}"
    return value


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
    """A row is correct only if all four criteria are 1. Also reports per size group."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    missing = [r["id"] for r in rows if any(r[c].strip() == "" for c in CRITERIA)]
    if missing:
        raise ValueError(f"{len(missing)} rows not reviewed yet, e.g. {missing[:3]}")
    ok = [all(r[c].strip() == "1" for c in CRITERIA) for r in rows]
    per_criterion = {c: sum(r[c].strip() == "1" for r in rows) for c in CRITERIA}
    per_size: dict[str, dict[str, int]] = {}
    for r, good in zip(rows, ok):
        g = per_size.setdefault(normalize_size(r.get("size", "")), {"audited": 0, "correct": 0})
        g["audited"] += 1
        g["correct"] += good
    needed = PASS_THRESHOLD * len(rows) / 100
    return {"audited": len(rows), "correct": sum(ok), "per_criterion": per_criterion,
            "per_size": dict(sorted(per_size.items())), "passed": sum(ok) >= needed}


def repair_audit_sheet(csv_path: str | Path) -> int:
    """Rewrite the sheet in place with Excel-mangled size labels fixed; return rows changed."""
    path = Path(csv_path)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields, rows = reader.fieldnames, list(reader)
    changed = 0
    for r in rows:
        fixed = normalize_size(r["size"])
        changed += fixed != r["size"]
        r["size"] = fixed
    if changed:
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return changed
