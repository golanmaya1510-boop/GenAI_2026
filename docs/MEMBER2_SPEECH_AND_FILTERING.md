# Member 2 (Eyal): Speech and filtering

This part takes Member 1's checked written/spoken pairs and turns them into two matched synthetic training sets, **E1** (validated) and **E2** (unvalidated), for Member 3.

## Dependencies on other members

| From | What | Where |
|---|---|---|
| Member 1 | `text_manifest.jsonl`, plus the shared `numasr.scope`, `numasr.schema` and `numasr.normalizer` | branch `Maya_PartA` |
| Member 3 | hours of real training audio (for the 0.5 ratio), and a decision on icefall's own noise augmentation | n/a |

This branch contains **only** `numasr/speech/`. It imports Member 1's shared modules, so it runs once both branches are integrated into main. Until then, its tests skip automatically when the normalizer is missing. Do not copy the normalizer here: there must be exactly one version.

## Pipeline

```
text_manifest.jsonl ─┐
voices.jsonl ────────┴─> synthesize ─> clean/*.wav + clean_manifest.jsonl  (+ broken.jsonl)
                          │  2 different voices per sentence, sizes balanced per voice
                          │  spoken text -> TTS; written text stays the label
                          │  checks: opens, 16 kHz mono, duration, silence, clipping; retry once
                          v
                        validate ─> validated_manifest.jsonl  (valid + reason + transcript)
                          │  Whisper (no prompt) -> shared normalizer
                          │  valid = exactly 1 number, same value, <= 30% WER on other words
                          v
                        augment ─> augmented/*.wav + augmented_manifest.jsonl
                          │  none 30% / noise 30% / reverb 20% / phone 20%, applied once to every clip
                          v
                        build-sets ─> E1_manifest.jsonl, E2_manifest.jsonl, sets_report.json
                             same count per size group, closest durations, ratio <= 0.5
```

Stats files written at each step (`synth_stats.json`, `validation_stats.json`, `augment_stats.json`, `sets_report.json`) contain the numbers the report needs:

- failures by voice and size
- invalid rates by size, voice and reason
- actual effect shares
- counts, hours, voice and effect distributions
- the E2 invalid fraction

## Commands

```bash
pip install -r requirements-speech.txt
python -m numasr.speech check-voices voices/voices.jsonl
python -m numasr.speech synthesize data/text/text_manifest.jsonl voices/voices.jsonl data/audio --limit 20   # pre-run test
python -m numasr.speech listen-sheet data/audio/clean_manifest.jsonl data/listen/pilot --mode pilot       # >= 18/20
python -m numasr.speech synthesize data/text/text_manifest.jsonl voices/voices.jsonl data/audio
python -m numasr.speech validate data/audio/clean_manifest.jsonl data/audio/validated_manifest.jsonl
python -m numasr.speech listen-sheet data/audio/validated_manifest.jsonl data/listen/validator --mode validator  # 50+50
python -m numasr.speech augment data/audio/validated_manifest.jsonl data/audio --noise-dir data/noise --rir-dir data/rir
python -m numasr.speech revalidate data/audio/augmented_manifest.jsonl -n 200                             # >= 95%
python -m numasr.speech listen-sheet data/audio/augmented_manifest.jsonl data/listen/aug --mode augmentation  # >= 38/40
python -m numasr.speech build-sets data/audio/augmented_manifest.jsonl data/sets --real-hours [REAL_HOURS]
python -m numasr.speech listen-score data/listen/validator
```

Offline demo, with no GPU and no models: add `--tts tone` to `synthesize`, `--asr fake` to `validate`, and `--no-codec` to `augment`. The audio is a test tone, **not speech**.

## Placeholders and open decisions

- **[Phonikud + voxtream2-he adapters]**: `numasr/speech/tts.py` defines the interface. Fill it in after installing both and checking their licenses. Backups: BlueTTS or Phonikud-Piper, behind the same interface.
- **[Reference voices]**: 10 voices (5 male, 5 female), consented volunteers or CC0 only. List them in `voices/voices.jsonl` with `ref_text`. Do not commit them if consent forbids it.
- **[Whisper model id]**: `ivrit-ai/whisper-large-v3-turbo-ct2`. Verify it on Hugging Face.
- **[Other-words WER threshold]**: 0.30 is the initial value. Agree on it with the team before full validation.
- **[Noise and RIR folders]**: non-speech noise (street, café, office) and room impulse responses, with licenses recorded. Without them, synthetic noise and RIRs are used and marked as such in the parameters.
- **[FFmpeg]**: needed for Opus in the phone effect. `--no-codec` applies the band-pass filter only and records `codec: null`.
- **[Real hours]**: Member 3 provides this for `--real-hours`.
- **Shared schema note**: `AudioRow` has no clip id field, so the stable clip id (`<text_id>_<voice_id>`) is stored in `meta.clip_id`. Ask the team whether to promote it to a top-level field.
