"""Component 2 - Synthetic Audio Validator (round-trip check).

    clean clip -> Whisper transcript (same settings, NO expected-text prompt)
               -> shared normalizer
               -> valid iff: exactly one number, same value as the label,
                             and <= 30% WER on the other words

Every clip is kept; it only gets valid=True/False and a reason, because the
unvalidated pool is needed for E2.

| Label 347 / transcript                      | result                  |
|---------------------------------------------|-------------------------|
| בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים     | valid   - same_value    |
| בכנס השתתפו 349 אנשים                        | invalid - wrong_number  |
| בכנס השתתפו אנשים                            | invalid - missing_number|
| 347                                         | invalid - other_words   |
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from numasr.normalizer import NORMALIZER_VERSION, NumberNormalizer
from numasr.schema import AudioRow, read_rows, write_jsonl

log = logging.getLogger(__name__)

MAX_OTHER_WER = 0.30   # spec: initial threshold - agree with the team before full validation

VALID = "same_value"
MISSING, WRONG, EXTRA, OTHER = "missing_number", "wrong_number", "extra_numbers", "other_words"


# --------------------------------------------------------------------------- #
# Transcribers
# --------------------------------------------------------------------------- #
class Transcriber(Protocol):
    name: str

    def transcribe(self, audio_path: str) -> str:
        ...


class FasterWhisperTranscriber:
    """ivrit.ai Whisper large-v3-turbo through faster-whisper.

    The settings are fixed and stored with every result, so all clips are
    judged identically. There is deliberately no `initial_prompt`: the expected
    text must never leak into the check.
    """

    DEFAULT_MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"   # [verify exact model id on Hugging Face]
    SETTINGS = {"language": "he", "beam_size": 5, "temperature": 0.0,
                "condition_on_previous_text": False, "vad_filter": False}

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto",
                 compute_type: str = "default") -> None:
        from faster_whisper import WhisperModel   # pip install faster-whisper

        self._model = WhisperModel(model, device=device, compute_type=compute_type)
        self.name = f"faster-whisper:{model}"

    def transcribe(self, audio_path: str) -> str:
        segments, _info = self._model.transcribe(audio_path, **self.SETTINGS)
        return " ".join(s.text.strip() for s in segments).strip()


# --------------------------------------------------------------------------- #
# The decision rule
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Validation:
    valid: bool
    reason: str
    transcript: str
    values: list[int]
    other_wer: float


_PUNCT = re.compile(r"[^\w\s]")


def _other_words(normalized_text: str) -> list[str]:
    """Words of a normalized sentence without the number tokens/punctuation."""
    words = _PUNCT.sub(" ", normalized_text.replace("-", " ")).split()
    return [w for w in words if not any(c.isdigit() for c in w)]


def word_error_rate(ref: list[str], hyp: list[str]) -> float:
    """Levenshtein distance on words / reference length."""
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def judge(label_written: str, label_number: int, transcript: str,
          normalizer: NumberNormalizer, max_other_wer: float = MAX_OTHER_WER) -> Validation:
    """Apply the spec's validity rule to one transcript."""
    hyp = normalizer.normalize(transcript)
    ref = normalizer.normalize(label_written)
    values = [s.value for s in hyp.spans]           # every detected number, in or out of scope
    wer = round(word_error_rate(_other_words(ref.text), _other_words(hyp.text)), 4)
    if not values:
        reason = MISSING
    elif len(values) > 1:
        reason = EXTRA
    elif values[0] != label_number:
        reason = WRONG
    elif wer > max_other_wer:
        reason = OTHER
    else:
        reason = VALID
    return Validation(reason == VALID, reason, transcript, values, wer)


# --------------------------------------------------------------------------- #
# Run over a manifest
# --------------------------------------------------------------------------- #
def validate_manifest(clean_manifest: str | Path, out_manifest: str | Path,
                      transcriber: Transcriber, max_other_wer: float = MAX_OTHER_WER) -> dict:
    """Transcribe + judge every clip; write the intermediate-handoff manifest."""
    normalizer = NumberNormalizer()
    rows = read_rows(clean_manifest, AudioRow)
    out_rows = []
    for i, row in enumerate(rows, start=1):
        result = judge(row.meta["written"], row.meta["number"],
                       transcriber.transcribe(row.audio_path), normalizer, max_other_wer)
        row.valid, row.reason = result.valid, result.reason
        row.meta.update({"transcript": result.transcript, "detected_values": result.values,
                         "other_wer": result.other_wer, "asr": transcriber.name,
                         "normalizer_version": NORMALIZER_VERSION})
        out_rows.append(row)
        if i % 200 == 0:
            log.info("validated %d/%d", i, len(rows))
    write_jsonl(out_manifest, out_rows)
    stats = invalid_rates(out_rows)
    stats["settings"] = {"max_other_wer": max_other_wer, "asr": transcriber.name,
                         "normalizer_version": NORMALIZER_VERSION}
    Path(out_manifest).with_name("validation_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    if stats["overall"]["invalid_rate"] > 0.30:
        log.warning("Invalid rate %.0f%% > 30%% - investigate before training (spec)",
                    100 * stats["overall"]["invalid_rate"])
    return stats


def revalidate_augmented(augmented_manifest: str | Path, transcriber: Transcriber,
                         n: int = 200, seed: int = 5) -> dict:
    """Spec check after augmentation: re-run Whisper on `n` previously valid
    clips (now augmented); target >= 95% still valid. Reported per effect."""
    import random

    normalizer = NumberNormalizer()
    rows = [r for r in read_rows(augmented_manifest, AudioRow) if r.valid]
    sample = random.Random(seed).sample(rows, min(n, len(rows)))
    per_effect: dict[str, list[bool]] = defaultdict(list)
    for r in sample:
        v = judge(r.meta["written"], r.meta["number"], transcriber.transcribe(r.audio_path), normalizer)
        per_effect[r.augmentation.get("effect", "?")].append(v.valid)
    still = sum(sum(v) for v in per_effect.values())
    return {"checked": len(sample), "still_valid": still,
            "rate": round(still / len(sample), 4) if sample else 0.0,
            "passed": bool(sample) and still >= 0.95 * len(sample),
            "by_effect": {e: {"n": len(v), "still_valid": sum(v)} for e, v in per_effect.items()}}


def invalid_rates(rows: list[AudioRow]) -> dict:
    """Invalid rate overall and by number size, voice and reason (for the report)."""
    def rate(group: list[AudioRow]) -> dict:
        bad = sum(not r.valid for r in group)
        return {"n": len(group), "invalid": bad, "invalid_rate": round(bad / len(group), 4) if group else 0.0}

    by_size, by_voice = defaultdict(list), defaultdict(list)
    for r in rows:
        by_size[r.meta["size"]].append(r)
        by_voice[r.voice_id].append(r)
    return {
        "overall": rate(rows),
        "by_size": {k: rate(v) for k, v in sorted(by_size.items())},
        "by_voice": {k: rate(v) for k, v in sorted(by_voice.items())},
        "by_reason": dict(Counter(r.reason for r in rows).most_common()),
    }


__all__ = ["FasterWhisperTranscriber", "Transcriber", "Validation", "judge",
           "validate_manifest", "invalid_rates", "word_error_rate", "MAX_OTHER_WER"]
