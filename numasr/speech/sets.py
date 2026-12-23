"""Construct the two matched synthetic training sets.

  E1 (validated)   : random sample of clips marked valid.
  E2 (unvalidated) : random sample of ALL technically usable clips, regardless
                     of validity -> a natural mix of valid and invalid clips.

Fairness rules (spec):
  * identical clip count in every number-size group (and so in total);
  * total durations as close as possible: E2 is drawn many times with
    recorded seeds and the draw closest in duration to E1 is kept;
  * synthetic/real hours ratio target 0.5: if E1 would exceed it, every
    group is reduced by the same factor (both sets);
  * too few valid clips in a group -> both sets shrink to that size. No
    padding with duplicates.
  * a clip in both sets is the identical augmented WAV + label.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from numasr.schema import AudioRow, read_rows, write_jsonl
from numasr.scope import SIZE_LABELS

TARGET_RATIO = 0.5
E2_DRAWS = 500


def _hours(rows: list[AudioRow]) -> float:
    return sum(r.duration for r in rows) / 3600


def build_sets(rows: list[AudioRow], real_hours: float | None, seed: int = 2026,
               ratio: float = TARGET_RATIO, draws: int = E2_DRAWS) -> tuple[list[AudioRow], list[AudioRow], dict]:
    """Return (E1, E2, report). `rows` = augmented manifest (all usable clips)."""
    by_group: dict[str, list[AudioRow]] = defaultdict(list)
    for r in rows:
        by_group[r.meta["size"]].append(r)
    valid_by_group = {g: [r for r in rs if r.valid] for g, rs in by_group.items()}

    # 1. Feasible size per group = number of valid clips (E1 can't be larger).
    n_per_group = {g: len(valid_by_group.get(g, [])) for g in SIZE_LABELS}

    # 2. Respect the synthetic/real ratio by scaling all groups equally.
    scale = 1.0
    if real_hours:
        budget = ratio * real_hours
        valid_hours = sum(_hours(v) for v in valid_by_group.values())
        if valid_hours > budget:
            scale = budget / valid_hours
            n_per_group = {g: math.floor(n * scale) for g, n in n_per_group.items()}

    rng = random.Random(seed)
    e1, e2, group_report = [], [], {}
    for g in SIZE_LABELS:
        n = n_per_group[g]
        pool_valid = sorted(valid_by_group.get(g, []), key=lambda r: r.meta["clip_id"])
        pool_all = sorted(by_group.get(g, []), key=lambda r: r.meta["clip_id"])
        e1_g = rng.sample(pool_valid, n)
        target = sum(r.duration for r in e1_g)
        # Several E2 draws, keep the one closest in duration to E1 (seed recorded).
        best, best_seed, best_gap = [], None, float("inf")
        for k in range(draws if n else 1):
            draw_seed = rng.randrange(2**31)
            cand = random.Random(draw_seed).sample(pool_all, n)
            gap = abs(sum(r.duration for r in cand) - target)
            if gap < best_gap:
                best, best_seed, best_gap = cand, draw_seed, gap
        e1 += e1_g
        e2 += best
        group_report[g] = {
            "clips": n, "valid_available": len(pool_valid), "pool": len(pool_all),
            "e1_seconds": round(target, 1),
            "e2_seconds": round(sum(r.duration for r in best), 1),
            "e2_draw_seed": best_seed,
            "e2_invalid": sum(not r.valid for r in best),
        }

    report = {
        "seed": seed,
        "ratio_target": ratio,
        "real_hours": real_hours,
        "scale_applied": round(scale, 4),
        "groups": group_report,
        "E1": _summary(e1, real_hours),
        "E2": _summary(e2, real_hours),
        "overlap_clips": len({r.meta["clip_id"] for r in e1} & {r.meta["clip_id"] for r in e2}),
        # Groups whose size was limited by the number of valid clips (spec:
        # report it; do not pad or change the sampling rules).
        "limited_by_valid_clips": [g for g, v in group_report.items()
                                   if scale == 1.0 and v["clips"] == v["valid_available"] < v["pool"]],
    }
    return e1, e2, report


def _summary(rows: list[AudioRow], real_hours: float | None) -> dict:
    hours = _hours(rows)
    return {
        "clips": len(rows),
        "hours": round(hours, 3),
        "synthetic_to_real": round(hours / real_hours, 3) if real_hours else None,
        "by_size": dict(Counter(r.meta["size"] for r in rows)),
        "by_voice": dict(sorted(Counter(r.voice_id for r in rows).items())),
        "by_effect": dict(Counter(r.augmentation.get("effect") for r in rows)),
        "invalid_fraction": round(sum(not r.valid for r in rows) / len(rows), 4) if rows else 0.0,
    }


def build_sets_from_files(augmented_manifest: str | Path, out_dir: str | Path,
                          real_hours: float | None, seed: int = 2026) -> dict:
    rows = read_rows(augmented_manifest, AudioRow)
    e1, e2, report = build_sets(rows, real_hours, seed)
    out_dir = Path(out_dir)
    write_jsonl(out_dir / "E1_manifest.jsonl", e1)
    write_jsonl(out_dir / "E2_manifest.jsonl", e2)
    (out_dir / "sets_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    return report
