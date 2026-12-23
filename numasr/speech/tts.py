"""TTS back-ends behind one small interface.

    class TTSBackend(Protocol):
        name: str
        sample_rate: int
        def synthesize(self, text, voice, seed) -> np.ndarray   # float32 mono

The spec's main system is Phonikud (Hebrew diacritics/pronunciation) +
voxtream2-he (zero-shot TTS); BlueTTS or Phonikud-Piper are backups. Their
Python APIs must be checked after installation, so their adapters below are
explicit [placeholders] that fail loudly instead of guessing an API.

`ToneTTS` is a deterministic, speech-SHAPED test signal (bursts per word).
It lets the whole pipeline (checks, validation, augmentation, E1/E2) run in
tests and in class demos without a GPU. It is NOT speech.
"""

from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from numasr.speech.audio import SAMPLE_RATE
from numasr.speech.voices import Voice


class TTSError(RuntimeError):
    """Synthesis failed for this clip (the pipeline retries once)."""


class TTSBackend(Protocol):
    name: str
    sample_rate: int

    def synthesize(self, text: str, voice: Voice, seed: int) -> np.ndarray:
        ...


class TextPreprocessor(Protocol):
    """Turns plain Hebrew into what the TTS model expects (e.g. diacritized)."""

    def __call__(self, text: str) -> str:
        ...


def identity(text: str) -> str:
    return text


# --------------------------------------------------------------------------- #
# Main system: Phonikud + voxtream2-he   ([placeholders] - fill after install)
# --------------------------------------------------------------------------- #
class PhonikudPreprocessor:
    """[Placeholder] Add Hebrew diacritics / phonemes with Phonikud.

    TODO(Member 2): install Phonikud, check its license, and replace the body
    of __call__ with the real call, e.g. `return self._model.<method>(text)`.
    Record the Phonikud version in the run metadata.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path

    def __call__(self, text: str) -> str:
        raise NotImplementedError(
            "[placeholder] Phonikud adapter not implemented yet: see numasr/speech/tts.py"
        )


class Voxtream2Backend:
    """[Placeholder] Zero-shot Hebrew TTS with voxtream2-he.

    Contract to implement:
      * input: spoken text (after the preprocessor), the voice's reference
        clip (voice.ref_audio + voice.ref_text) and an integer seed,
      * output: float32 mono numpy array at `self.sample_rate`,
      * deterministic for the same (text, voice, seed) when possible
        (seed torch / numpy / random before generating).
    """

    name = "voxtream2-he"

    def __init__(self, checkpoint: str = "[voxtream2-he checkpoint]", device: str = "cuda",
                 preprocessor: TextPreprocessor | None = None) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.preprocess = preprocessor or PhonikudPreprocessor()
        self.sample_rate = 24_000  # [placeholder] use the model's real output rate

    def synthesize(self, text: str, voice: Voice, seed: int) -> np.ndarray:
        raise NotImplementedError(
            "[placeholder] voxtream2-he adapter not implemented yet: see numasr/speech/tts.py"
        )


# --------------------------------------------------------------------------- #
# Offline test signal
# --------------------------------------------------------------------------- #
class ToneTTS:
    """Deterministic speech-like signal: one harmonic burst per word.

    Voice gender changes the base pitch; the seed jitters timing and pitch.
    Optional fault injection (for tests): `broken_every=n` returns silence
    for every n-th call.
    """

    name = "tone-test-signal"
    sample_rate = SAMPLE_RATE

    def __init__(self, broken_every: int = 0) -> None:
        self.broken_every = broken_every
        self.calls = 0

    def synthesize(self, text: str, voice: Voice, seed: int) -> np.ndarray:
        self.calls += 1
        sr = self.sample_rate
        rng = np.random.default_rng([seed, zlib.crc32(voice.voice_id.encode())])
        n_words = max(1, len(text.split()))
        if self.broken_every and self.calls % self.broken_every == 0:
            return np.zeros(int(0.3 * sr * n_words), dtype=np.float32)  # "broken" clip
        f0 = 120.0 if voice.gender == "m" else 210.0
        pieces = [np.zeros(int(0.15 * sr), dtype=np.float32)]
        for _ in range(n_words):
            dur = rng.uniform(0.22, 0.38)
            t = np.arange(int(dur * sr)) / sr
            pitch = f0 * rng.uniform(0.9, 1.1)
            tone = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in (1, 2, 3))
            envelope = np.sin(np.pi * t / dur) ** 2
            pieces.append((0.25 * tone * envelope).astype(np.float32))
            pieces.append(np.zeros(int(rng.uniform(0.05, 0.12) * sr), dtype=np.float32))
        pieces.append(np.zeros(int(0.15 * sr), dtype=np.float32))
        return np.concatenate(pieces)
