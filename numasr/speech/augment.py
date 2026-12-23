"""Component 3 - Audio Augmenter.

The same policy is applied ONCE to every technically usable clip (valid and
invalid alike), so E1 and E2 are later sampled from the same processed files.

| effect | share | imitates                       | parameters recorded              |
|--------|-------|--------------------------------|----------------------------------|
| none   | 30%   | clean audio                    | -                                |
| noise  | 30%   | street / café / office         | snr_db (10-25), noise file+offset|
| reverb | 20%   | distance from the microphone   | rt60_s, rir source               |
| phone  | 20%   | calls and voice notes          | band 300-3400 Hz, opus bitrate   |

Never: background speech, truncation, speed/pitch change, clipping.
Output stays 16 kHz mono WAV with the same length and the same label.

Background noise and room impulse responses come from folders of WAV files
([placeholder]: e.g. non-speech noise from a CC0/CC-BY corpus such as MUSAN
"noise", and real RIRs). Without folders, a synthetic fallback (coloured noise,
exponential-decay RIR) is used and is recorded as such in the parameters.

Note for Member 3: the icefall recipe may add its own on-the-fly noise
(MUSAN). Agree on disabling it for synthetic clips or on applying it equally
to E0-E2, to avoid duplicate augmentation.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from numasr.schema import AudioRow, read_rows, write_jsonl
from numasr.speech.audio import SAMPLE_RATE, check_wav, read_wav, resample, write_wav

EFFECT_SHARES: dict[str, float] = {"none": 0.30, "noise": 0.30, "reverb": 0.20, "phone": 0.20}
SNR_RANGE_DB = (10.0, 25.0)
RT60_RANGE_S = (0.2, 0.7)
PHONE_BAND_HZ = (300.0, 3400.0)
OPUS_BITRATES_K = (8, 12, 16)
PEAK_LIMIT = 0.98


def assign_effects(clip_ids: list[str], seed: int,
                   shares: dict[str, float] = EFFECT_SHARES) -> dict[str, str]:
    """Exact-share assignment (largest remainder), shuffled reproducibly."""
    n = len(clip_ids)
    raw = {e: s * n for e, s in shares.items()}
    counts = {e: int(v) for e, v in raw.items()}
    for e in sorted(raw, key=lambda e: raw[e] - counts[e], reverse=True)[: n - sum(counts.values())]:
        counts[e] += 1
    labels = [e for e, c in counts.items() for _ in range(c)]
    rng = np.random.default_rng(seed)
    rng.shuffle(labels)
    return dict(zip(sorted(clip_ids), labels))


@dataclass
class Augmenter:
    noise_dir: Path | None = None
    rir_dir: Path | None = None
    use_codec: bool = True            # Opus via FFmpeg for the phone effect
    _noise_files: list[Path] = field(default_factory=list, init=False)
    _rir_files: list[Path] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.noise_dir:
            self._noise_files = sorted(Path(self.noise_dir).glob("*.wav"))
        if self.rir_dir:
            self._rir_files = sorted(Path(self.rir_dir).glob("*.wav"))
        if self.use_codec and shutil.which("ffmpeg") is None:
            raise RuntimeError("FFmpeg not found: install it, or pass use_codec=False "
                               "(the phone effect then records codec=None)")

    # ---- public --------------------------------------------------------- #
    def apply(self, audio: np.ndarray, effect: str, seed: int) -> tuple[np.ndarray, dict]:
        rng = np.random.default_rng(seed)
        if effect == "none":
            out, params = audio.copy(), {}
        elif effect == "noise":
            out, params = self._noise(audio, rng)
        elif effect == "reverb":
            out, params = self._reverb(audio, rng)
        elif effect == "phone":
            out, params = self._phone(audio, rng)
        else:
            raise ValueError(f"unknown effect {effect!r}")
        out = out[: len(audio)]
        if len(out) < len(audio):                       # codec padding loss -> pad, never truncate
            out = np.pad(out, (0, len(audio) - len(out)))
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > PEAK_LIMIT:                           # scale down instead of clipping
            out = out * (PEAK_LIMIT / peak)
            params["gain"] = round(PEAK_LIMIT / peak, 4)
        return out.astype(np.float32), params

    # ---- effects -------------------------------------------------------- #
    def _noise(self, audio: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        snr = float(rng.uniform(*SNR_RANGE_DB))
        if self._noise_files:
            f = self._noise_files[rng.integers(len(self._noise_files))]
            noise, sr, _ = read_wav(f)
            noise = resample(noise, sr)
            reps = int(np.ceil(len(audio) / max(len(noise), 1))) + 1
            noise = np.tile(noise, reps)
            offset = int(rng.integers(0, len(noise) - len(audio) + 1))
            noise = noise[offset: offset + len(audio)]
            source = {"noise_file": f.name, "offset": offset}
        else:
            noise = _pink_noise(len(audio), rng)
            source = {"noise_file": None, "noise_type": "synthetic_pink"}
        speech_power = np.mean(audio[np.abs(audio) > 1e-4] ** 2) if np.any(np.abs(audio) > 1e-4) else 1e-8
        noise_power = np.mean(noise ** 2) or 1e-12
        noise = noise * np.sqrt(speech_power / (noise_power * 10 ** (snr / 10)))
        return audio + noise, {"snr_db": round(snr, 2), **source}

    def _reverb(self, audio: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        from scipy.signal import fftconvolve

        if self._rir_files:
            f = self._rir_files[rng.integers(len(self._rir_files))]
            rir, sr, _ = read_wav(f)
            rir, params = resample(rir, sr), {"rir_file": f.name}
        else:
            rt60 = float(rng.uniform(*RT60_RANGE_S))
            rir, params = _synthetic_rir(rt60, rng), {"rir_file": None, "rt60_s": round(rt60, 3)}
        rir = rir / (np.max(np.abs(rir)) or 1.0)
        wet = fftconvolve(audio, rir)[: len(audio)]
        # keep loudness comparable to the dry clip
        wet *= np.sqrt(np.mean(audio ** 2) / (np.mean(wet ** 2) or 1e-12))
        return wet, params

    def _phone(self, audio: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(4, PHONE_BAND_HZ, btype="bandpass", fs=SAMPLE_RATE, output="sos")
        out = sosfiltfilt(sos, audio)
        params: dict = {"band_hz": list(PHONE_BAND_HZ), "codec": None}
        if self.use_codec:
            kbps = int(rng.choice(OPUS_BITRATES_K))
            out = _opus_roundtrip(out, kbps)
            params.update({"codec": "opus", "bitrate_kbps": kbps})
        return out, params


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise via spectral shaping (stand-in for real background noise)."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n)
    spectrum /= np.sqrt(np.maximum(freqs, freqs[1] if n > 1 else 1.0))
    noise = np.fft.irfft(spectrum, n)
    return (noise / (np.std(noise) or 1.0)).astype(np.float32)


def _synthetic_rir(rt60: float, rng: np.random.Generator) -> np.ndarray:
    """Exponentially decaying noise tail with a direct-path impulse."""
    n = int(rt60 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60) * 0.3   # -60 dB at rt60
    tail[0] = 1.0
    return tail.astype(np.float32)


def _opus_roundtrip(audio: np.ndarray, kbps: int) -> np.ndarray:
    """Encode to Opus and decode back to 16 kHz mono with FFmpeg."""
    with tempfile.TemporaryDirectory() as tmp:
        src, enc, dst = Path(tmp, "in.wav"), Path(tmp, "x.opus"), Path(tmp, "out.wav")
        write_wav(src, audio)
        quiet = ["-hide_banner", "-loglevel", "error", "-y"]
        subprocess.run(["ffmpeg", *quiet, "-i", src, "-c:a", "libopus", "-b:a", f"{kbps}k", enc], check=True)
        subprocess.run(["ffmpeg", *quiet, "-i", enc, "-ar", str(SAMPLE_RATE), "-ac", "1", dst], check=True)
        decoded, _, _ = read_wav(dst)
    return decoded


# --------------------------------------------------------------------------- #
# Run over a manifest
# --------------------------------------------------------------------------- #
def augment_manifest(validated_manifest: str | Path, out_dir: str | Path, augmenter: Augmenter,
                     seed: int = 2026) -> dict:
    """Augment every clip once; write augmented_manifest.jsonl + augment_stats.json."""
    out_dir = Path(out_dir)
    rows = read_rows(validated_manifest, AudioRow)
    effects = assign_effects([r.meta["clip_id"] for r in rows], seed)
    out_rows, problems = [], Counter()
    for row in rows:
        clip_id = row.meta["clip_id"]
        effect = effects[clip_id]
        effect_seed = zlib.crc32(f"{seed}:aug:{clip_id}".encode())
        audio, sr, _ = read_wav(row.audio_path)
        out, params = augmenter.apply(audio, effect, effect_seed)
        path = out_dir / "augmented" / f"{clip_id}.wav"
        write_wav(path, out, sr)
        report = check_wav(path)
        if not report.ok or abs(report.duration - row.duration) > 0.01:
            problems[clip_id] += 1
        row.meta["clean_path"] = row.audio_path
        row.audio_path = str(path)
        row.augmentation = {"effect": effect, "seed": effect_seed, **params}
        out_rows.append(row)
    write_jsonl(out_dir / "augmented_manifest.jsonl", out_rows)
    actual = Counter(r.augmentation["effect"] for r in out_rows)
    stats = {
        "clips": len(out_rows),
        "effect_counts": dict(actual),
        "effect_shares": {e: round(c / len(out_rows), 4) for e, c in actual.items()} if out_rows else {},
        "target_shares": EFFECT_SHARES,
        "format_or_length_problems": sorted(problems),
        "noise_source": "files" if augmenter._noise_files else "synthetic_pink",
        "rir_source": "files" if augmenter._rir_files else "synthetic",
        "codec": "opus" if augmenter.use_codec else None,
        "seed": seed,
    }
    (out_dir / "augment_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    return stats
