"""Command line for Member 2's pipeline. Typical order:

  python -m numasr.speech check-voices  voices/voices.jsonl
  python -m numasr.speech synthesize    data/text/text_manifest.jsonl voices/voices.jsonl data/audio
  python -m numasr.speech validate      data/audio/clean_manifest.jsonl data/audio/validated_manifest.jsonl
  python -m numasr.speech augment       data/audio/validated_manifest.jsonl data/audio --noise-dir N --rir-dir R
  python -m numasr.speech revalidate    data/audio/augmented_manifest.jsonl
  python -m numasr.speech build-sets    data/audio/augmented_manifest.jsonl data/sets --real-hours 10
  python -m numasr.speech listen-sheet  data/audio/validated_manifest.jsonl data/listen/validator --mode validator
  python -m numasr.speech listen-score  data/listen/validator

`--tts tone` / `--asr fake` run everything offline with test signals (demo only).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _tts(name: str):
    from numasr.speech.tts import ToneTTS, Voxtream2Backend

    return ToneTTS() if name == "tone" else Voxtream2Backend()


def _asr(name: str, model: str | None, manifest: Path):
    if name == "fake":
        from numasr.speech.testing import EchoTranscriber

        return EchoTranscriber(manifest)
    from numasr.speech.validate import FasterWhisperTranscriber

    return FasterWhisperTranscriber(model) if model else FasterWhisperTranscriber()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m numasr.speech")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check-voices"); c.add_argument("voices", type=Path)

    s = sub.add_parser("synthesize")
    s.add_argument("text_manifest", type=Path); s.add_argument("voices", type=Path); s.add_argument("out", type=Path)
    s.add_argument("--tts", choices=("voxtream2", "tone"), default="voxtream2")
    s.add_argument("--limit", type=int, help="only the first N sentences (e.g. 20 for the pre-run test)")
    s.add_argument("--seed", type=int, default=2026)

    v = sub.add_parser("validate")
    v.add_argument("clean_manifest", type=Path); v.add_argument("out_manifest", type=Path)
    v.add_argument("--asr", choices=("whisper", "fake"), default="whisper"); v.add_argument("--model")
    v.add_argument("--max-other-wer", type=float, default=0.30)

    a = sub.add_parser("augment")
    a.add_argument("validated_manifest", type=Path); a.add_argument("out", type=Path)
    a.add_argument("--noise-dir", type=Path); a.add_argument("--rir-dir", type=Path)
    a.add_argument("--no-codec", action="store_true", help="skip Opus (if FFmpeg is unavailable)")
    a.add_argument("--seed", type=int, default=2026)

    r = sub.add_parser("revalidate")
    r.add_argument("augmented_manifest", type=Path); r.add_argument("-n", type=int, default=200)
    r.add_argument("--asr", choices=("whisper", "fake"), default="whisper"); r.add_argument("--model")

    b = sub.add_parser("build-sets")
    b.add_argument("augmented_manifest", type=Path); b.add_argument("out", type=Path)
    b.add_argument("--real-hours", type=float, help="hours of real training audio (Member 3)")
    b.add_argument("--seed", type=int, default=2026)

    ls = sub.add_parser("listen-sheet")
    ls.add_argument("manifest", type=Path); ls.add_argument("out", type=Path)
    ls.add_argument("--mode", choices=("validator", "augmentation", "pilot"), required=True)

    sc = sub.add_parser("listen-score"); sc.add_argument("folder", type=Path)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result: object

    if args.cmd == "check-voices":
        from numasr.speech.voices import check_voices, load_voices

        voices = load_voices(args.voices)
        problems = check_voices(voices)
        result = {"voices": len(voices), "problems": problems}
    elif args.cmd == "synthesize":
        from numasr.speech.synthesize import synthesize_all
        from numasr.speech.voices import load_voices

        result = synthesize_all(args.text_manifest, load_voices(args.voices), _tts(args.tts),
                                args.out, args.seed, args.limit)
    elif args.cmd == "validate":
        from numasr.speech.validate import validate_manifest

        result = validate_manifest(args.clean_manifest, args.out_manifest,
                                   _asr(args.asr, args.model, args.clean_manifest), args.max_other_wer)
    elif args.cmd == "augment":
        from numasr.speech.augment import Augmenter, augment_manifest

        aug = Augmenter(args.noise_dir, args.rir_dir, use_codec=not args.no_codec)
        result = augment_manifest(args.validated_manifest, args.out, aug, args.seed)
    elif args.cmd == "revalidate":
        from numasr.speech.validate import revalidate_augmented

        result = revalidate_augmented(args.augmented_manifest,
                                      _asr(args.asr, args.model, args.augmented_manifest), args.n)
    elif args.cmd == "build-sets":
        from numasr.speech.sets import build_sets_from_files

        result = build_sets_from_files(args.augmented_manifest, args.out, args.real_hours, args.seed)
    elif args.cmd == "listen-sheet":
        from numasr.schema import AudioRow, read_rows
        from numasr.speech.listening import make_sheet, stratified_sample

        rows = read_rows(args.manifest, AudioRow)
        if args.mode == "validator":
            sample = stratified_sample(rows, lambda r: "valid" if r.valid else "invalid",
                                       {"valid": 50, "invalid": 50})
        elif args.mode == "augmentation":
            sample = stratified_sample(rows, lambda r: r.augmentation.get("effect", "?"),
                                       {e: 10 for e in ("none", "noise", "reverb", "phone")})
        else:
            sample = stratified_sample(rows, lambda r: "pilot", {"pilot": 20})
        make_sheet(sample, args.out / "sheet.csv", args.out / "key.csv")
        result = {"items": len(sample), "sheet": str(args.out / "sheet.csv")}
    else:
        from numasr.speech.listening import score_sheet

        result = score_sheet(args.folder / "sheet.csv", args.folder / "key.csv")

    print(json.dumps(result, ensure_ascii=False, indent=2, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
