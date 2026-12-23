"""Blind listening tests required by the spec.

| when                      | sample                         | target                |
|---------------------------|--------------------------------|-----------------------|
| before the full TTS run   | 20 test sentences              | >= 18 correct number  |
| after validation          | 50 valid + 50 invalid clips    | >= 48/50 valid correct|
| after augmentation        | 40 clips (10 per effect)       | >= 38 understandable  |

`make_sheet` writes two CSVs:
  sheet.csv  - what the listener sees: item id, audio path, expected number
               (no validity, no effect -> blind)
  key.csv    - hidden answer key: item id -> clip id, group (valid/invalid/effect)
The listener fills `heard_correct_number` and `understandable` with 1/0.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

from numasr.schema import AudioRow

SHEET_COLS = ("item", "audio_path", "expected_number", "heard_correct_number", "understandable", "notes")


def stratified_sample(rows: list[AudioRow], group_of: Callable[[AudioRow], str],
                      n_per_group: dict[str, int], seed: int = 11) -> list[tuple[str, AudioRow]]:
    """Pick n clips from each group, e.g. {"valid": 50, "invalid": 50}."""
    groups: dict[str, list[AudioRow]] = defaultdict(list)
    for r in rows:
        groups[group_of(r)].append(r)
    rng = random.Random(seed)
    picked = []
    for g, n in n_per_group.items():
        pool = sorted(groups.get(g, []), key=lambda r: r.meta["clip_id"])
        picked += [(g, r) for r in rng.sample(pool, min(n, len(pool)))]
    rng.shuffle(picked)          # blind: mix the groups
    return picked


def make_sheet(sample: list[tuple[str, AudioRow]], sheet_csv: str | Path, key_csv: str | Path) -> None:
    sheet_csv, key_csv = Path(sheet_csv), Path(key_csv)
    sheet_csv.parent.mkdir(parents=True, exist_ok=True)
    with sheet_csv.open("w", encoding="utf-8-sig", newline="") as fs, \
            key_csv.open("w", encoding="utf-8-sig", newline="") as fk:
        ws, wk = csv.writer(fs), csv.writer(fk)
        ws.writerow(SHEET_COLS)
        wk.writerow(("item", "clip_id", "group", "voice_id", "size"))
        for i, (group, r) in enumerate(sample, start=1):
            item = f"L{i:03d}"
            ws.writerow((item, r.audio_path, r.meta["number"], "", "", ""))
            wk.writerow((item, r.meta["clip_id"], group, r.voice_id, r.meta["size"]))


def score_sheet(sheet_csv: str | Path, key_csv: str | Path) -> dict:
    """Per group: how many clips had the correct number / were understandable."""
    with Path(sheet_csv).open(encoding="utf-8-sig", newline="") as f:
        answers = {r["item"]: r for r in csv.DictReader(f)}
    with Path(key_csv).open(encoding="utf-8-sig", newline="") as f:
        key = list(csv.DictReader(f))
    result: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct_number": 0, "understandable": 0})
    for k in key:
        a = answers[k["item"]]
        if a["heard_correct_number"].strip() == "" or a["understandable"].strip() == "":
            raise ValueError(f"item {k['item']} not filled in yet")
        g = result[k["group"]]
        g["n"] += 1
        g["correct_number"] += a["heard_correct_number"].strip() == "1"
        g["understandable"] += a["understandable"].strip() == "1"
    # For the validator test: invalid clips judged correct = false rejections.
    return dict(result)
