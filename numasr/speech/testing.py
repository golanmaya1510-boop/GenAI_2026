"""Offline stand-ins for tests and class demos (never for real data)."""

from __future__ import annotations

from pathlib import Path

from numasr.schema import AudioRow, read_rows


class EchoTranscriber:
    """Pretends to be Whisper: returns the clip's spoken text from the manifest.

    `corrupt_every=k` replaces the number in every k-th clip's transcript
    with a wrong one, to imitate TTS/ASR number errors.
    """

    name = "fake-echo-asr"

    def __init__(self, manifest: str | Path | None = None, corrupt_every: int = 4) -> None:
        self.texts: dict[str, str] = {}
        self.corrupt_every = corrupt_every
        if manifest:
            self.add(read_rows(manifest, AudioRow))

    def add(self, rows: list[AudioRow]) -> None:
        for r in rows:
            self.texts[str(Path(r.audio_path))] = r.meta["spoken"]

    def transcribe(self, audio_path: str) -> str:
        text = self.texts[str(Path(audio_path))]
        index = sorted(self.texts).index(str(Path(audio_path)))
        if self.corrupt_every and index % self.corrupt_every == 0:
            words = text.split()
            return " ".join(words[: len(words) // 2] + ["שבע"] + words[len(words) // 2:])  # extra number
        return text
