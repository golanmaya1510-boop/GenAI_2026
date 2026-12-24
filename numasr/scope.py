"""Project number scope - the single source of truth for "which numbers count".

The spec limits the pilot to whole counting numbers 2-9,999, split into four
size groups. Every member (generation, validation, scoring) must use these
exact constants, so they live here and nowhere else.
"""

from __future__ import annotations

MIN_VALUE = 2
MAX_VALUE = 9_999

# Ordered (label, low, high) - labels are the strings stored in JSONL "size".
SIZE_GROUPS: tuple[tuple[str, int, int], ...] = (
    ("2-10", 2, 10),
    ("11-99", 11, 99),
    ("100-999", 100, 999),
    ("1000-9999", 1_000, 9_999),
)
SIZE_LABELS: tuple[str, ...] = tuple(label for label, _, _ in SIZE_GROUPS)

# The four text registers requested by the spec.
STYLES: tuple[str, ...] = ("news", "whatsapp", "call_center", "lecture")


def in_scope(value: int) -> bool:
    """True if `value` is a counting number inside the project scope."""
    return MIN_VALUE <= value <= MAX_VALUE


def size_group(value: int) -> str:
    """Return the size-group label of `value` (e.g. 347 -> "100-999").

    Raises ValueError for out-of-scope values, so silent scope creep is
    impossible.
    """
    for label, low, high in SIZE_GROUPS:
        if low <= value <= high:
            return label
    raise ValueError(f"{value} is outside the project scope {MIN_VALUE}-{MAX_VALUE}")


def group_range(label: str) -> tuple[int, int]:
    """Return (low, high) for a size-group label."""
    for name, low, high in SIZE_GROUPS:
        if name == label:
            return low, high
    raise KeyError(f"Unknown size group {label!r}; expected one of {SIZE_LABELS}")
