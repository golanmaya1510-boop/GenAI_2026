"""Speech and filtering (Member 2): synthetic audio from Member 1's text
pairs to the two matched training sets E1 and E2.

    voices.py      reference voices + licensing/balance rules
    tts.py         TTS back-ends (voxtream2-he [placeholder], offline ToneTTS)
    synthesize.py  Component 1: 2 clips/sentence, technical checks, retry once
    validate.py    Component 2: Whisper round-trip with the shared normalizer
    augment.py     Component 3: none / noise / reverb / phone, applied once
    sets.py        E1 (validated) and E2 (unvalidated), matched per size group
    listening.py   blind listening sheets + scoring
    audio.py       WAV I/O, resampling, technical checks

Depends on Member 1's shared modules: numasr.scope, numasr.schema and
numasr.normalizer (on branch Maya_PartA; available after team integration).

Run:  python -m numasr.speech --help
"""
