"""Rule-based Hebrew number normalizer (inverse text normalization).

Input : Hebrew text, e.g. "שלחנו לשלוש מאות ארבעים ושבעה אנשים"
Output: ordered values [347] and normalized text "שלחנו ל-347 אנשים"

How it works (three small passes - easy to debug and to explain):

  1. Tokenize   Split on whitespace, peel off punctuation, split hyphens
                ("ל-250" -> prefix "ל" + "250"). Punctuation = a hard break.
  2. Atoms      Look every token up in the lexicon after removing up to three
                prefix letters (ו ה ב כ ל מ ש). Merge local pairs:
                  unit + עשר/עשרה  -> teen      (שלוש עשרה = 13)
                  unit + מאות      -> hundreds  (שלוש מאות = 300)
                  unit + אלפים/אלף -> thousands (שלושת אלפים = 3000, 3 אלפים)
  3. Group      Join neighbouring atoms whose magnitude strictly decreases
                (thousands > hundreds > tens > teen/ten > unit); tens may only be
                followed by a unit. "ארבע חמש" -> two numbers [4, 5] because a
                unit can never follow a unit.

Design rules taken from the spec:
  * "אחד"/"אחת" count only inside a larger number ("אף אחד" -> []).
  * Context exclusions (באר שבע, יום שני, ...) live in lexicon.EXCLUSIONS.
  * The normalizer never sees the expected label, so it cannot "guess".
  * `values` holds only in-scope values (2-9,999 by default); every recognized
    number is still converted to digits in `text` and listed in `spans`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from numasr.normalizer import lexicon as lx
from numasr.scope import MAX_VALUE, MIN_VALUE

# Bump MAJOR for behaviour changes that alter scores, MINOR for new rules
# that only fix failures, PATCH for refactors. Every model must be re-scored
# whenever this changes (spec: "rescore every model if it changes").
NORMALIZER_VERSION = "1.1.0"

_MAQAF = "־"                                   # Hebrew hyphen ־
_NIQQUD = re.compile(r"[֑-ׇ]")            # vowel points / cantillation
_PUNCT_SPLIT = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)
_DIGITS = re.compile(r"^([והבכלמש]{0,3})(\d{1,3}(?:,\d{3})+|\d+)$")

_TEEN, _DIGIT = "teen", "digit"
_LEVEL = {lx.THOUSAND: 4, lx.HUNDRED: 3, lx.TENS: 2, _TEEN: 1, lx.TEN: 1, lx.UNIT: 0}


# --------------------------------------------------------------------------- #
# Public result types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NumberSpan:
    """One recognized number in the input text."""

    value: int
    surface: str        # the original text it came from, e.g. "ושלוש מאות"
    prefix: str         # attached prefix letters, e.g. "ו", "ל", "מה"
    in_scope: bool      # inside [min_value, max_value]
    from_digits: bool   # True for "347", False for words / mixed forms


@dataclass(frozen=True)
class NormalizationResult:
    """What `normalize()` returns."""

    values: list[int]                       # in-scope values, in text order
    text: str                               # numbers rewritten as digits
    spans: tuple[NumberSpan, ...] = field(default=())
    version: str = NORMALIZER_VERSION


# --------------------------------------------------------------------------- #
# Internal structures
# --------------------------------------------------------------------------- #
@dataclass
class _Piece:
    """A token (or hyphen part of a token) with its surrounding punctuation."""

    core: str
    prefix: str = ""          # prefix separated by a hyphen ("ל-250")
    lead: str = ""
    trail: str = ""
    glue: str = " "           # what followed it in the input: " ", "-" or ""
    break_after: bool = False
    blocked: bool = False     # next to %, ₪, $ ... -> never a counting number

    def render(self) -> str:
        pre = f"{self.prefix}-" if self.prefix else ""
        return f"{self.lead}{pre}{self.core}{self.trail}"


@dataclass
class _Atom:
    value: int
    kind: str
    start: int                # first piece index
    end: int                  # last piece index (inclusive)
    prefix: str = ""
    bare: str = ""

    @property
    def level(self) -> int:
        return _LEVEL.get(self.kind, -1)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
_PREFIX_RE = re.compile(lx.PREFIX_PATTERN)


def _is_prefix(s: str) -> bool:
    """A valid stack of prefix letters in Hebrew order (ו, ש/כש, one of בלכמ, ה)."""
    return 0 < len(s) <= lx.MAX_PREFIX_LEN and _PREFIX_RE.fullmatch(s) is not None


def _bare_candidates(word: str) -> list[str]:
    """All readings of `word` with 0-3 leading prefix letters removed."""
    out = [word]
    for k in range(1, min(lx.MAX_PREFIX_LEN, len(word) - 1) + 1):
        if _is_prefix(word[:k]):
            out.append(word[k:])
        else:
            break
    return out


def _split_prefix(word: str) -> tuple[str, str] | None:
    """Return (prefix, bare) if `word` is a lexicon word with optional prefixes.

    Tries the shortest prefix first, so "שש" stays "שש" (not ש + ש).
    """
    for k, bare in enumerate(_bare_candidates(word)):
        if bare in lx.LEXICON:
            return word[:k], bare
    return None


def _tokenize(text: str) -> list[_Piece]:
    text = _NIQQUD.sub("", text.replace(_MAQAF, "-"))
    pieces: list[_Piece] = []
    raws = text.split()
    for raw in raws:
        lead, core, trail = _PUNCT_SPLIT.match(raw).groups()
        blocked = any(c in lx.NON_COUNTING_MARKS for c in lead + trail)
        parts = core.split("-") if core else [""]
        # Glue prefix-only parts to the next part: "ל-250" -> ("ל", "250").
        split: list[tuple[str, str]] = []
        pending = ""
        for j, part in enumerate(parts):
            if j < len(parts) - 1 and _is_prefix(part):
                pending += part
                continue
            if part or j == len(parts) - 1:
                split.append((pending, part))
            pending = ""
        for j, (prefix, part) in enumerate(split):
            first, last = j == 0, j == len(split) - 1
            pieces.append(_Piece(
                core=part,
                prefix=prefix,
                lead=lead if first else "",
                trail=trail if last else "",
                glue=" " if last else "-",
                # Punctuation breaks numbers; so does "3-4" (a range of two).
                break_after=(last and bool(trail)) or (not last and part.isdigit()),
                blocked=blocked,
            ))
    for a, b in zip(pieces, pieces[1:]):
        if b.lead:
            a.break_after = True
    if pieces:
        pieces[-1].glue = ""
    return pieces


# --------------------------------------------------------------------------- #
# The normalizer
# --------------------------------------------------------------------------- #
class NumberNormalizer:
    """Shared Hebrew Number Normalizer.

    >>> NumberNormalizer().normalize("שלחנו ל-250 אנשים").values
    [250]
    """

    version = NORMALIZER_VERSION

    def __init__(self, min_value: int = MIN_VALUE, max_value: int = MAX_VALUE) -> None:
        self.min_value = min_value
        self.max_value = max_value

    # ---- public API ------------------------------------------------------ #
    def normalize(self, text: str) -> NormalizationResult:
        pieces = _tokenize(text)
        groups = self._group(self._merge(self._atoms(pieces), pieces), pieces)

        spans: list[NumberSpan] = []
        out: list[str] = []
        starts = {g[0].start: g for g in groups}
        i = 0
        while i < len(pieces):
            group = starts.get(i)
            if group is None:
                out.append(pieces[i].render() + pieces[i].glue)
                i += 1
                continue
            first, last = pieces[group[0].start], pieces[group[-1].end]
            value = sum(a.value for a in group)
            prefix = group[0].prefix
            surface = "".join(p.render() + p.glue for p in pieces[group[0].start:group[-1].end + 1])
            spans.append(NumberSpan(
                value=value,
                surface=surface.strip(" -"),
                prefix=prefix,
                in_scope=self.min_value <= value <= self.max_value,
                from_digits=any(a.kind == _DIGIT for a in group),
            ))
            pre = f"{prefix}-" if prefix else ""
            out.append(f"{first.lead}{pre}{value}{last.trail}{last.glue}")
            i = group[-1].end + 1

        return NormalizationResult(
            values=[s.value for s in spans if s.in_scope],
            text="".join(out).strip(),
            spans=tuple(spans),
            version=self.version,
        )

    def extract_values(self, text: str) -> list[int]:
        """Shortcut: only the ordered in-scope values."""
        return self.normalize(text).values

    # ---- pass 1: single-token atoms -------------------------------------- #
    def _atoms(self, pieces: list[_Piece]) -> list[_Atom | None]:
        atoms: list[_Atom | None] = []
        for i, p in enumerate(pieces):
            atoms.append(None if p.blocked or not p.core else self._atom(i, pieces))
        return atoms

    def _atom(self, i: int, pieces: list[_Piece]) -> _Atom | None:
        p = pieces[i]
        m = _DIGITS.match(p.core)
        if m:
            digits = m.group(2).replace(",", "")
            if len(digits) > 1 and digits.startswith("0"):
                return None  # phone numbers, IDs, codes
            return _Atom(int(digits), _DIGIT, i, i, p.prefix + m.group(1), digits)

        found = _split_prefix(p.core)
        if found is None:
            return None
        word_prefix, bare = found
        value, kind = lx.LEXICON[bare]

        # Context exclusions (city names, weekdays, idioms...).
        prev = pieces[i - 1].core if i > 0 and not pieces[i - 1].break_after else None
        nxt = pieces[i + 1].core if i + 1 < len(pieces) and not p.break_after else None
        for before, word, after in lx.EXCLUSIONS:
            if word != bare:
                continue
            if before is not None and (prev is None or before not in _bare_candidates(prev)):
                continue
            if after is not None and (nxt is None or after not in _bare_candidates(nxt)):
                continue
            return None
        if bare in lx.CONSTRUCT_NEEDS_DEFINITE and not (nxt and nxt.startswith("ה")):
            return None
        # "השני" / "השתי" = ordinal "the second", not the count 2.
        if bare in lx.ORDINAL_AMBIGUOUS and lx.ORDINAL_PREFIX_LETTER in word_prefix:
            return None
        return _Atom(value, kind, i, i, p.prefix + word_prefix, bare)

    # ---- pass 1b: local merges (teens, hundreds, thousands) -------------- #
    def _merge(self, atoms: list[_Atom | None], pieces: list[_Piece]) -> list[_Atom]:
        merged: list[_Atom] = []
        i = 0
        while i < len(atoms):
            cur = atoms[i]
            if cur is None:
                i += 1
                continue
            j = i
            while j + 1 < len(atoms) and not pieces[j].break_after:
                nxt = atoms[j + 1]
                if nxt is None or nxt.prefix:
                    break
                if cur.kind in (lx.UNIT, lx.TEEN_ONLY) and nxt.bare in lx.TEEN_SUFFIXES:
                    cur = _Atom(cur.value + 10, _TEEN, cur.start, nxt.end, cur.prefix, cur.bare)
                elif nxt.kind == lx.MULT100 and (
                    (cur.kind == lx.UNIT and cur.value >= 2) or cur.kind == _DIGIT
                ):
                    cur = _Atom(cur.value * 100, lx.HUNDRED, cur.start, nxt.end, cur.prefix, cur.bare)
                elif (nxt.kind == lx.MULT1000 or nxt.bare == "אלף") and (
                    (cur.kind == lx.UNIT and cur.value >= 2)
                    or cur.kind in (lx.TEN, _TEEN, _DIGIT)
                ):
                    cur = _Atom(cur.value * 1000, lx.THOUSAND, cur.start, nxt.end, cur.prefix, cur.bare)
                else:
                    break
                j += 1
            # Leftover "שנים" ("years") and bare multipliers are not numbers.
            if cur.kind not in (lx.TEEN_ONLY, lx.MULT100, lx.MULT1000):
                merged.append(cur)
            i = j + 1
        return merged

    # ---- pass 2: compose multi-word numbers ------------------------------ #
    def _group(self, atoms: list[_Atom], pieces: list[_Piece]) -> list[list[_Atom]]:
        groups: list[list[_Atom]] = []
        for atom in atoms:
            if groups and self._can_join(groups[-1], atom, pieces):
                groups[-1].append(atom)
            else:
                groups.append([atom])
        # "אחד"/"אחת" alone (e.g. "אף אחד") is not a counting number.
        return [g for g in groups if not (sum(a.value for a in g) == 1 and g[0].kind != _DIGIT)]

    @staticmethod
    def _can_join(group: list[_Atom], atom: _Atom, pieces: list[_Piece]) -> bool:
        last = group[-1]
        if atom.start != last.end + 1 or pieces[last.end].break_after:
            return False
        if _DIGIT in (last.kind, atom.kind) or group[0].kind == _DIGIT:
            return False
        if atom.prefix not in ("", "ו"):
            return False
        if last.level == _LEVEL[lx.TENS]:
            return atom.kind == lx.UNIT          # עשרים ושלוש, never עשרים עשר
        return 0 <= atom.level < last.level


# Module-level default instance + function shortcuts.
_DEFAULT = NumberNormalizer()


def normalize(text: str) -> NormalizationResult:
    """Normalize Hebrew `text` with the default project scope (2-9,999)."""
    return _DEFAULT.normalize(text)


def extract_values(text: str) -> list[int]:
    """Ordered in-scope numeric values found in `text`."""
    return _DEFAULT.extract_values(text)
