"""Shared JSONL schema (the "data contract" from the spec).

One row per line, UTF-8, Hebrew written as real characters (not \\u escapes).

    TextRow   - Member 1 -> Member 2   (written/spoken sentence pairs)
    AudioRow  - Member 2 -> Member 3   (synthetic clips, valid/invalid)
    TestRow   - Member 4               (frozen real test set)

Only the fields listed in the spec are required. Anything extra goes in the
optional `meta` dict, so the core contract never changes silently.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Iterator, TypeVar

from numasr.scope import SIZE_LABELS, STYLES, in_scope, size_group


@dataclass
class TextRow:
    """One accepted sentence pair. Example:

    {"id": "txt_00347", "number": 347, "size": "100-999", "style": "news",
     "written": "בכנס השתתפו 347 אנשים",
     "spoken": "בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים"}
    """

    id: str
    number: int
    size: str
    style: str
    written: str  # label text: number as digits, no commas
    spoken: str   # TTS input: number as Hebrew words
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Raise ValueError if the row breaks the shared contract."""
        if not in_scope(self.number):
            raise ValueError(f"{self.id}: number {self.number} out of scope")
        if self.size != size_group(self.number):
            raise ValueError(f"{self.id}: size {self.size!r} != {size_group(self.number)!r}")
        if self.style not in STYLES:
            raise ValueError(f"{self.id}: unknown style {self.style!r}")
        if not self.written.strip() or not self.spoken.strip():
            raise ValueError(f"{self.id}: empty written/spoken text")


@dataclass
class AudioRow:
    """One synthetic clip (owned by Member 2; defined here so all agree)."""

    text_id: str
    audio_path: str
    voice_id: str
    duration: float
    seed: int
    valid: bool | None = None          # None = not validated yet
    reason: str | None = None          # e.g. "same_value", "wrong_number"
    augmentation: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestRow:
    """One real evaluation clip (owned by Member 4)."""

    __test__ = False  # stop pytest from treating this class as a test case

    id: str
    source: str            # "eval-d1" | "eval-whatsapp"
    recording_id: str
    audio_path: str
    text: str
    numbers: list[int]
    size: list[str] | str
    checked_by: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


Row = TypeVar("Row", TextRow, AudioRow, TestRow)


def write_jsonl(path: str | Path, rows: Iterable[Any], append: bool = False) -> int:
    """Write dataclass rows (or plain dicts) as JSONL. Returns rows written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a" if append else "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            data = asdict(row) if hasattr(row, "__dataclass_fields__") else dict(row)
            if not data.get("meta"):
                data.pop("meta", None)  # keep files minimal when meta is empty
            fh.write(json.dumps(data, ensure_ascii=False) + "\n")
            count += 1
    return count


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one dict per non-empty line."""
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc


def read_rows(path: str | Path, row_type: type[Row]) -> list[Row]:
    """Read a JSONL file into dataclass rows, ignoring unknown keys."""
    known = {f.name for f in fields(row_type)}
    return [row_type(**{k: v for k, v in d.items() if k in known}) for d in iter_jsonl(path)]


__all__ = [
    "TextRow", "AudioRow", "TestRow",
    "write_jsonl", "iter_jsonl", "read_rows",
    "SIZE_LABELS", "STYLES",
]
