"""Audio helpers: 16 kHz mono WAV in/out, resampling, technical checks.

All clips in the project are stored as 16-bit PCM, 16 kHz, mono WAV.
In memory, audio is a float32 numpy array in [-1, 1].
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000

# Technical-check thresholds (agree with the team; recorded in reports).
MIN_DURATION_S = 0.8
MAX_DURATION_S = 30.0
MIN_SEC_PER_WORD = 0.10      # faster than this -> truncated/garbled
MAX_SEC_PER_WORD = 1.20      # slower than this -> long silences/babble
SILENCE_DBFS = -45.0         # 20 ms frame below this = silent
MAX_SILENT_FRACTION = 0.60
CLIP_LEVEL = 0.999
MAX_CLIPPED_FRACTION = 0.001


def write_wav(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Save float audio as 16-bit PCM mono WAV (values are clipped to [-1, 1])."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int, int]:
    """Return (float32 audio of the first channel, sample rate, channels)."""
    with wave.open(str(path), "rb") as wf:
        sr, channels, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {8 * width}-bit")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels)[:, 0]
    return data, sr, channels


def resample(audio: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    """High-quality polyphase resampling (scipy)."""
    if sr_in == sr_out:
        return audio.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr_in, sr_out)
    return resample_poly(audio, sr_out // g, sr_in // g).astype(np.float32)


def rms_db(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    return 20 * np.log10(max(rms, 1e-10))


def silent_fraction(audio: np.ndarray, sr: int = SAMPLE_RATE, frame_s: float = 0.02) -> float:
    n = int(sr * frame_s)
    frames = audio[: len(audio) // n * n].reshape(-1, n) if len(audio) >= n else audio.reshape(1, -1)
    frame_db = 20 * np.log10(np.maximum(np.sqrt(np.mean(frames ** 2, axis=1)), 1e-10))
    return float(np.mean(frame_db < SILENCE_DBFS))


@dataclass(frozen=True)
class TechReport:
    ok: bool
    reasons: tuple[str, ...]
    duration: float


def check_wav(path: str | Path, n_words: int | None = None) -> TechReport:
    """Technical checks from the spec: opens, format, silence, clipping, duration.

    `n_words` (words in the spoken text) enables the plausible-duration check.
    """
    try:
        audio, sr, channels = read_wav(path)
    except Exception as exc:  # unreadable/corrupt file
        return TechReport(False, (f"unreadable:{type(exc).__name__}",), 0.0)
    reasons: list[str] = []
    if sr != SAMPLE_RATE:
        reasons.append("wrong_sample_rate")
    if channels != 1:
        reasons.append("not_mono")
    duration = len(audio) / sr if sr else 0.0
    if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
        reasons.append("duration_out_of_range")
    elif n_words:
        per_word = duration / n_words
        if not MIN_SEC_PER_WORD <= per_word <= MAX_SEC_PER_WORD:
            reasons.append("implausible_duration")
    if audio.size and silent_fraction(audio, sr) > MAX_SILENT_FRACTION:
        reasons.append("mostly_silent")
    if audio.size and np.mean(np.abs(audio) >= CLIP_LEVEL) > MAX_CLIPPED_FRACTION:
        reasons.append("clipping")
    return TechReport(not reasons, tuple(reasons), round(duration, 3))
