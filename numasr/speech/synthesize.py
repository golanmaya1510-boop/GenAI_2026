"""Component 1 - Speech Synthesizer.

    text_manifest.jsonl (Member 1)  +  voices.jsonl
        -> plan: 2 different voices per sentence, sizes balanced per voice
        -> TTS(spoken text) -> 16 kHz mono WAV -> technical checks
        -> retry a broken clip once (new seed), then drop it
    =>  clean/<clip_id>.wav, clean_manifest.jsonl, broken.jsonl, synth_stats.json

Only the SPOKEN text goes to TTS; the WRITTEN text stays the label.
Clips with wrong numbers are NOT dropped here (they are needed for E2).
"""

from __future__ import annotations

import json
import logging
import random
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from numasr.schema import AudioRow, iter_jsonl, write_jsonl
from numasr.speech.audio import check_wav, resample, write_wav
from numasr.speech.tts import TTSBackend, TTSError
from numasr.speech.voices import Voice

log = logging.getLogger(__name__)

CLIPS_PER_SENTENCE = 2


@dataclass(frozen=True)
class ClipPlan:
    clip_id: str
    text_id: str
    number: int
    size: str
    written: str
    spoken: str
    voice: Voice
    seed: int


def clip_seed(base_seed: int, clip_id: str, attempt: int = 0) -> int:
    """Stable per-clip seed (same clip -> same seed on every machine)."""
    return zlib.crc32(f"{base_seed}:{clip_id}:{attempt}".encode())


def plan_clips(text_rows: list[dict], voices: list[Voice], seed: int = 2026,
               per_sentence: int = CLIPS_PER_SENTENCE) -> list[ClipPlan]:
    """Assign `per_sentence` DIFFERENT voices to each sentence.

    Greedy balancing: inside each size group, every sentence gets the voices
    used least so far in that group (random tie-break), so each voice gets an
    equal share of every number size.
    """
    if len(voices) < per_sentence:
        raise ValueError(f"need at least {per_sentence} voices, got {len(voices)}")
    rng = random.Random(seed)
    used: dict[str, Counter] = defaultdict(Counter)
    plans = []
    for row in text_rows:
        counts = used[row["size"]]
        order = sorted(voices, key=lambda v: (counts[v.voice_id], rng.random()))
        for voice in order[:per_sentence]:
            counts[voice.voice_id] += 1
            clip_id = f"{row['id']}_{voice.voice_id}"
            plans.append(ClipPlan(clip_id, row["id"], row["number"], row["size"],
                                  row["written"], row["spoken"], voice, clip_seed(seed, clip_id)))
    return plans


def synthesize_all(text_manifest: str | Path, voices: list[Voice], tts: TTSBackend,
                   out_dir: str | Path, seed: int = 2026, limit: int | None = None) -> dict:
    """Run TTS for every planned clip. Returns summary statistics."""
    out_dir = Path(out_dir)
    wav_dir = out_dir / "clean"
    text_rows = list(iter_jsonl(text_manifest))[:limit]
    plans = plan_clips(text_rows, voices, seed)
    manifest, broken = out_dir / "clean_manifest.jsonl", out_dir / "broken.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("", encoding="utf-8")
    broken.write_text("", encoding="utf-8")

    stats = {"planned": len(plans), "ok": 0, "ok_after_retry": 0, "broken": 0,
             "broken_by_voice": Counter(), "broken_by_size": Counter(), "reasons": Counter()}
    for i, plan in enumerate(plans, start=1):
        path = wav_dir / f"{plan.clip_id}.wav"
        n_words = len(plan.spoken.split())
        report, used_seed, attempts = None, plan.seed, 0
        for attempt in range(2):                      # spec: retry broken files once
            attempts = attempt + 1
            used_seed = plan.seed if attempt == 0 else clip_seed(seed, plan.clip_id, attempt)
            try:
                audio = tts.synthesize(plan.spoken, plan.voice, used_seed)
                write_wav(path, resample(audio, tts.sample_rate))
                report = check_wav(path, n_words)
            except (TTSError, ValueError, RuntimeError) as exc:
                report = None
                stats["reasons"][f"tts_error:{type(exc).__name__}"] += 1
                continue
            if report.ok:
                break
            stats["reasons"].update(report.reasons)

        meta = {"clip_id": plan.clip_id, "number": plan.number, "size": plan.size,
                "written": plan.written, "spoken": plan.spoken, "gender": plan.voice.gender,
                "tts": tts.name, "attempts": attempts}
        if report is not None and report.ok:
            row = AudioRow(text_id=plan.text_id, audio_path=str(path), voice_id=plan.voice.voice_id,
                           duration=report.duration, seed=used_seed, meta=meta)
            write_jsonl(manifest, [row], append=True)
            stats["ok"] += 1
            stats["ok_after_retry"] += attempts > 1
        else:
            stats["broken"] += 1
            stats["broken_by_voice"][plan.voice.voice_id] += 1
            stats["broken_by_size"][plan.size] += 1
            write_jsonl(broken, [{**meta, "voice_id": plan.voice.voice_id,
                                  "reasons": list(report.reasons) if report else ["tts_error"]}],
                        append=True)
            path.unlink(missing_ok=True)
        if i % 200 == 0:
            log.info("synthesized %d/%d clips", i, len(plans))

    stats["pass_rate"] = round(stats["ok"] / stats["planned"], 4) if plans else 0.0
    (out_dir / "synth_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2, default=dict), encoding="utf-8")
    return stats
