"""Import hand-written (or externally generated) sentence pairs.

Instead of calling an LLM from code, sentences can be written elsewhere and
saved as raw JSONL, one pair per line:

    {"number": 347, "style": "news", "gender": "m",
     "written": "בכנס השתתפו 347 אנשים מכל הארץ",
     "spoken":  "בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים מכל הארץ",
     "target": "100-999#17", "attempt": 1,          # optional, for retry tracking
     "colloquial": true}                            # optional: everyday (not prescriptive)
                                                    # number gender, allowed in WhatsApp

The importer runs every new line through the SAME checks as the pipeline
(`check_pair` + shared normalizer + duplicate tracking), then

    accepted -> appended to text_manifest.jsonl as TextRow (txt_00001, ...)
    rejected -> appended to drops.jsonl with the reasons
    always   -> stats.json recomputed from manifest + drops

It is safe to run repeatedly on a growing raw file: every raw line that was
already processed is remembered (imported_lines.txt, a hash per line) and
skipped, and IDs continue from the existing manifest.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from numasr.normalizer import NORMALIZER_VERSION, NumberNormalizer
from numasr.schema import TextRow, iter_jsonl, write_jsonl
from numasr.scope import SIZE_LABELS, STYLES, size_group
from numasr.textgen.checks import check_pair
from numasr.textgen.pipeline import DROPS_NAME, MANIFEST_NAME, STATS_NAME
from numasr.textgen.prompts import PROMPT_VERSION
from numasr.textgen.sampler import GENDERS, Target

SOURCE_NAME = "claude-code-manual"
IMPORTED_NAME = "imported_lines.txt"
MAX_ATTEMPTS = 3  # first try + 2 retries (spec)


@dataclass
class ImportResult:
    new_lines: int = 0
    skipped_already_imported: int = 0
    accepted: int = 0
    rejected: int = 0
    rejected_examples: list[dict] = field(default_factory=list)


def _line_key(line: str) -> str:
    """Stable identity of a raw line (whitespace-insensitive JSON)."""
    try:
        canonical = json.dumps(json.loads(line), ensure_ascii=False, sort_keys=True)
    except json.JSONDecodeError:
        canonical = line.strip()
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def _parse(raw: dict) -> tuple[Target | None, list[str]]:
    """Validate the raw fields and build the Target the checks need."""
    problems = []
    missing = [k for k in ("number", "style", "gender", "written", "spoken") if k not in raw]
    if missing:
        return None, [f"missing_fields:{'/'.join(missing)}"]
    try:
        number = int(raw["number"])
        size = size_group(number)
    except (TypeError, ValueError):
        return None, ["out_of_scope_number"]
    if raw["style"] not in STYLES:
        problems.append("bad_style")
    if raw["gender"] not in GENDERS:
        problems.append("bad_gender")
    if problems:
        return None, problems
    return Target(number=number, size=size, style=raw["style"], gender=raw["gender"]), []


def import_raw(raw_path: str | Path, out_dir: str | Path, require_num2words: bool = True,
               source: str = SOURCE_NAME) -> ImportResult:
    """Check and import every not-yet-imported line of `raw_path`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest, drops, imported = out / MANIFEST_NAME, out / DROPS_NAME, out / IMPORTED_NAME

    # ---- resume state -------------------------------------------------- #
    seen: set[str] = set()
    next_id = 1
    if manifest.exists():
        for row in iter_jsonl(manifest):
            seen.add(" ".join(row["written"].split()))
            next_id = max(next_id, int(row["id"].split("_")[1]) + 1)
    done = set(imported.read_text(encoding="utf-8").split()) if imported.exists() else set()

    normalizer = NumberNormalizer()
    result = ImportResult()
    new_keys: list[str] = []
    with Path(raw_path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            key = _line_key(line)
            if key in done:
                result.skipped_already_imported += 1
                continue
            done.add(key)
            new_keys.append(key)
            result.new_lines += 1

            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                raw, target, reasons = {"line": line.strip()}, None, ["bad_json"]
            else:
                target, reasons = _parse(raw)
            if target is not None:
                reasons = check_pair(target, raw["written"].strip(), raw["spoken"].strip(),
                                     normalizer, seen, require_num2words)

            if target is not None and not reasons:
                meta = {"gender": target.gender, "llm": source, "prompt_version": PROMPT_VERSION,
                        "normalizer_version": NORMALIZER_VERSION}
                for optional in ("target", "attempt", "colloquial"):
                    if optional in raw:
                        meta[optional] = raw[optional]
                row = TextRow(id=f"txt_{next_id:05d}", number=target.number, size=target.size,
                              style=target.style, written=raw["written"].strip(),
                              spoken=raw["spoken"].strip(), meta=meta)
                row.validate()
                write_jsonl(manifest, [row], append=True)
                seen.add(" ".join(row.written.split()))
                next_id += 1
                result.accepted += 1
            else:
                drop = {**raw, "size": target.size if target else None,
                        "reasons": reasons, "raw_line": line_no}
                write_jsonl(drops, [drop], append=True)
                result.rejected += 1
                if len(result.rejected_examples) < 20:
                    result.rejected_examples.append(drop)

    if new_keys:
        with imported.open("a", encoding="utf-8") as fh:
            fh.write("".join(k + "\n" for k in new_keys))
    write_import_stats(out)
    return result


def write_import_stats(out_dir: str | Path) -> dict:
    """Recompute stats.json from the manifest and the drop log (idempotent)."""
    out = Path(out_dir)
    groups: dict[str, dict] = {g: {"accepted": 0, "rejected_attempts": 0, "accepted_after_retry": 0,
                                    "dropped_targets": 0, "failure_reasons": Counter(),
                                    "styles": Counter(), "genders": Counter()} for g in SIZE_LABELS}
    accepted_targets: set[str] = set()
    if (out / MANIFEST_NAME).exists():
        for row in iter_jsonl(out / MANIFEST_NAME):
            g = groups[row["size"]]
            meta = row.get("meta", {})
            g["accepted"] += 1
            g["styles"][row["style"]] += 1
            g["genders"][meta.get("gender", "?")] += 1
            g["accepted_after_retry"] += int(meta.get("attempt", 1)) > 1
            if "target" in meta:
                accepted_targets.add(meta["target"])
    failed_attempts: dict[str, set[int]] = defaultdict(set)
    if (out / DROPS_NAME).exists():
        for drop in iter_jsonl(out / DROPS_NAME):
            if drop.get("size") in groups:
                g = groups[drop["size"]]
                g["rejected_attempts"] += 1
                g["failure_reasons"].update(r.split(":")[0] for r in drop["reasons"])
            if "target" in drop:
                failed_attempts[drop["target"]].add(int(drop.get("attempt", 1)))
    # A target is dropped when all allowed attempts failed and none was accepted.
    for target, attempts in failed_attempts.items():
        size = target.split("#")[0]
        if target not in accepted_targets and len(attempts) >= MAX_ATTEMPTS and size in groups:
            groups[size]["dropped_targets"] += 1

    data = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "llm": SOURCE_NAME,
        "prompt_version": PROMPT_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "groups": {
            size: {**{k: v for k, v in g.items() if not isinstance(v, Counter)},
                   "acceptance_rate": round(g["accepted"] / (g["accepted"] + g["rejected_attempts"]), 4)
                   if g["accepted"] + g["rejected_attempts"] else None,
                   "failure_reasons": dict(g["failure_reasons"].most_common()),
                   "styles": dict(g["styles"]), "genders": dict(g["genders"])}
            for size, g in groups.items()
        },
    }
    (out / STATS_NAME).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data
