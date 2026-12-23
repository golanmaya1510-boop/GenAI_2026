"""Step 1 of the Text Generator: *code* chooses the numbers (not the LLM).

For each size group we draw a balanced, reproducible stream of targets:
  * numbers spread evenly over the group (no value repeats until all are used),
  * styles (registers) rotated so each gets ~25%,
  * grammatical gender alternated so both masculine and feminine forms appear.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Iterator

from numasr.scope import STYLES, group_range

GENDERS = ("m", "f")


@dataclass(frozen=True)
class Target:
    """One requested sentence: which number, in which register and gender."""

    number: int
    size: str
    style: str
    gender: str  # "m" or "f" - gender of the counted noun


def iter_targets(size: str, seed: int) -> Iterator[Target]:
    """Endless, reproducible stream of targets for one size group.

    Numbers are drawn without replacement from a shuffled deck; when the deck
    is empty (e.g. "2-10" has only 9 values) it is reshuffled. Styles and
    genders cycle in independent shuffled blocks so their shares stay balanced
    even if generation stops early.
    """
    rng = random.Random(f"{seed}:{size}")  # independent stream per group
    low, high = group_range(size)

    def deck(items: list) -> Iterator:
        while True:
            block = list(items)
            rng.shuffle(block)
            yield from block

    numbers = deck(list(range(low, high + 1)))
    styles = deck(list(STYLES))
    genders = deck(list(GENDERS))
    for number, style, gender in zip(numbers, styles, genders):
        yield Target(number=number, size=size, style=style, gender=gender)


def take(size: str, n: int, seed: int) -> list[Target]:
    """First `n` targets of a group (handy for tests and dry runs)."""
    return list(itertools.islice(iter_targets(size, seed), n))
