"""Reference voices for zero-shot TTS, and the rules they must follow.

voices.jsonl - one line per voice:
  {"voice_id": "v01", "gender": "f", "ref_audio": "voices/v01.wav",
   "ref_text": "<exact transcript of the reference clip>",
   "license": "consent", "source": "volunteer"}

Spec rules enforced by `check_voices`:
  * only consented volunteers or CC0 recordings,
  * never ivrit.ai speakers or test-set speakers,
  * balanced male/female (10 voices -> 5 + 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from numasr.schema import iter_jsonl

ALLOWED_LICENSES = frozenset({"consent", "CC0"})
FORBIDDEN_SOURCE_WORDS = ("ivrit", "eval-d1", "eval-whatsapp", "test")


@dataclass(frozen=True)
class Voice:
    voice_id: str
    gender: str          # "m" | "f"
    ref_audio: str
    ref_text: str = ""
    license: str = ""
    source: str = ""


def load_voices(path: str | Path) -> list[Voice]:
    base = Path(path).parent
    voices = []
    for d in iter_jsonl(path):
        ref = Path(d["ref_audio"])
        d["ref_audio"] = str(ref if ref.is_absolute() else base / ref)
        voices.append(Voice(**{k: d.get(k, "") for k in Voice.__dataclass_fields__}))
    return voices


def check_voices(voices: list[Voice], forbidden_speakers: set[str] = frozenset(),
                 check_files: bool = True) -> list[str]:
    """Return a list of problems (empty = OK to use)."""
    problems = []
    ids = [v.voice_id for v in voices]
    if len(ids) != len(set(ids)):
        problems.append("duplicate voice_id")
    for v in voices:
        if v.gender not in ("m", "f"):
            problems.append(f"{v.voice_id}: gender must be 'm' or 'f'")
        if v.license not in ALLOWED_LICENSES:
            problems.append(f"{v.voice_id}: license {v.license!r} not in {sorted(ALLOWED_LICENSES)}")
        if any(w in v.source.lower() for w in FORBIDDEN_SOURCE_WORDS) or v.voice_id in forbidden_speakers:
            problems.append(f"{v.voice_id}: source {v.source!r} is a forbidden speaker pool")
        if check_files and not Path(v.ref_audio).exists():
            problems.append(f"{v.voice_id}: reference audio missing ({v.ref_audio})")
    males = sum(v.gender == "m" for v in voices)
    if abs(males - (len(voices) - males)) > 1:
        problems.append(f"unbalanced genders: {males} male / {len(voices) - males} female")
    return problems
