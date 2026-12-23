"""Tests for Member 2's pipeline, run fully offline with ToneTTS (test signal)
and EchoTranscriber (fake ASR). Real TTS/Whisper quality is checked by the
listening tests, not here."""

import csv
import json
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("numasr.normalizer", reason="needs Member 1's shared modules (branch Maya_PartA)")
num2words = pytest.importorskip("num2words").num2words

from numasr.normalizer import NumberNormalizer  # noqa: E402
from numasr.schema import AudioRow, read_rows, write_jsonl  # noqa: E402
from numasr.speech.audio import SAMPLE_RATE, check_wav, read_wav, write_wav  # noqa: E402
from numasr.speech.augment import Augmenter, assign_effects, augment_manifest  # noqa: E402
from numasr.speech.listening import make_sheet, score_sheet, stratified_sample  # noqa: E402
from numasr.speech.sets import build_sets  # noqa: E402
from numasr.speech.synthesize import plan_clips, synthesize_all  # noqa: E402
from numasr.speech.testing import EchoTranscriber  # noqa: E402
from numasr.speech.tts import ToneTTS  # noqa: E402
from numasr.speech.validate import judge, validate_manifest, word_error_rate  # noqa: E402
from numasr.speech.voices import Voice, check_voices  # noqa: E402

NORM = NumberNormalizer()
VOICES = [Voice(f"v{i:02d}", "m" if i % 2 else "f", f"voices/v{i:02d}.wav", license="consent",
                source="volunteer") for i in range(1, 11)]
NUMBERS = {"2-10": [3, 5, 7, 9], "11-99": [14, 27, 58, 99], "100-999": [120, 347, 506, 999],
           "1000-9999": [1000, 2500, 4321, 9999]}


@pytest.fixture
def text_manifest(tmp_path):
    rows, i = [], 1
    for size, numbers in NUMBERS.items():
        for n in numbers:
            rows.append({"id": f"txt_{i:05d}", "number": n, "size": size, "style": "news",
                         "written": f"לפי הדיווח הגיעו {n} מתנדבים לאירוע במרכז העיר",
                         "spoken": f"לפי הדיווח הגיעו {num2words(n, lang='he', gender='m')} מתנדבים לאירוע במרכז העיר"})
            i += 1
    path = tmp_path / "text_manifest.jsonl"
    write_jsonl(path, rows)
    return path


# Validator rule (spec table) ----------------------------------------------- #
LABEL = "בכנס השתתפו 347 אנשים"


@pytest.mark.parametrize("transcript, valid, reason", [
    ("בכנס השתתפו שלוש מאות ארבעים ושבעה אנשים", True, "same_value"),
    ("בכנס השתתפו 347 אנשים", True, "same_value"),
    ("בכנס השתתפו 349 אנשים", False, "wrong_number"),
    ("בכנס השתתפו אנשים", False, "missing_number"),
    ("347", False, "other_words"),
    ("בכנס השתתפו 347 אנשים ו-5 ילדים", False, "extra_numbers"),
])
def test_judge_spec_examples(transcript, valid, reason):
    v = judge(LABEL, 347, transcript, NORM)
    assert (v.valid, v.reason) == (valid, reason)


def test_word_error_rate():
    assert word_error_rate(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert word_error_rate(["a", "b", "c"], ["a", "x"]) == pytest.approx(2 / 3)
    assert word_error_rate([], []) == 0


# Voices --------------------------------------------------------------------- #
def test_voice_rules():
    assert check_voices(VOICES, check_files=False) == []
    bad = VOICES[:4] + [Voice("x1", "m", "x.wav", license="CC-BY", source="ivrit.ai crawl")]
    problems = " ".join(check_voices(bad, check_files=False))
    assert "license" in problems and "forbidden" in problems
    assert "unbalanced" in " ".join(check_voices([v for v in VOICES if v.gender == "m"], check_files=False))


# Synthesizer ---------------------------------------------------------------- #
def test_plan_two_different_voices_balanced(text_manifest):
    rows = [json.loads(l) for l in text_manifest.read_text(encoding="utf-8").splitlines()]
    rows = rows * 5   # 20 sentences per group
    plans = plan_clips(rows, VOICES)
    assert len(plans) == 2 * len(rows)
    for a, b in zip(plans[::2], plans[1::2]):
        assert a.text_id == b.text_id and a.voice.voice_id != b.voice.voice_id
    per_group = Counter((p.size, p.voice.voice_id) for p in plans)
    for size in NUMBERS:
        counts = [per_group[(size, v.voice_id)] for v in VOICES]
        assert max(counts) - min(counts) <= 1


def test_synthesize_writes_16k_mono_and_retries(text_manifest, tmp_path):
    stats = synthesize_all(text_manifest, VOICES, ToneTTS(broken_every=5), tmp_path / "audio")
    rows = read_rows(tmp_path / "audio" / "clean_manifest.jsonl", AudioRow)
    assert stats["planned"] == 32 and stats["ok"] == len(rows)
    assert stats["ok_after_retry"] > 0          # broken clips recovered on retry
    for r in rows:
        audio, sr, ch = read_wav(r.audio_path)
        assert (sr, ch) == (SAMPLE_RATE, 1) and check_wav(r.audio_path).ok
        assert r.meta["spoken"] and r.meta["written"]   # spoken -> TTS, written kept as label


def test_tech_check_flags_silence_and_clipping(tmp_path):
    write_wav(tmp_path / "silent.wav", np.zeros(SAMPLE_RATE * 2, dtype=np.float32))
    assert "mostly_silent" in check_wav(tmp_path / "silent.wav").reasons
    loud = np.sign(np.sin(np.linspace(0, 2000, SAMPLE_RATE * 2))).astype(np.float32)
    write_wav(tmp_path / "loud.wav", loud)
    assert "clipping" in check_wav(tmp_path / "loud.wav").reasons


# Full offline pipeline ------------------------------------------------------ #
@pytest.fixture
def validated(text_manifest, tmp_path):
    synthesize_all(text_manifest, VOICES, ToneTTS(), tmp_path / "audio")
    clean = tmp_path / "audio" / "clean_manifest.jsonl"
    validate_manifest(clean, tmp_path / "audio" / "validated_manifest.jsonl", EchoTranscriber(clean))
    return tmp_path / "audio" / "validated_manifest.jsonl"


def test_validation_keeps_every_clip(validated):
    rows = read_rows(validated, AudioRow)
    assert len(rows) == 32
    reasons = Counter(r.reason for r in rows)
    # The fake ASR corrupts 1 clip in 4 by inserting a number word; depending on
    # where it lands this is "extra_numbers" or (if it joins the number) "wrong_number".
    assert reasons["same_value"] == 24
    assert reasons["extra_numbers"] + reasons["wrong_number"] == 8
    stats = json.loads(validated.with_name("validation_stats.json").read_text(encoding="utf-8"))
    assert stats["overall"]["invalid"] == 8 and set(stats["by_size"]) == set(NUMBERS)


def test_assign_effects_exact_shares():
    effects = assign_effects([f"c{i}" for i in range(100)], seed=1)
    assert Counter(effects.values()) == {"none": 30, "noise": 30, "reverb": 20, "phone": 20}


@pytest.mark.parametrize("effect", ["none", "noise", "reverb", "phone"])
def test_effects_keep_length_and_never_clip(effect):
    audio = ToneTTS().synthesize("אחת שתיים שלוש ארבע חמש", VOICES[0], seed=3)
    out, params = Augmenter(use_codec=False).apply(audio, effect, seed=9)
    assert len(out) == len(audio) and np.max(np.abs(out)) <= 0.98 + 1e-6
    if effect == "noise":
        assert 10 <= params["snr_db"] <= 25
        noise = out - audio
        voiced = np.abs(audio) > 1e-4
        snr = 10 * np.log10(np.mean(audio[voiced] ** 2) / np.mean(noise ** 2))
        assert snr == pytest.approx(params["snr_db"], abs=1.0)


def test_augment_then_build_matched_sets(validated, tmp_path):
    stats = augment_manifest(validated, tmp_path / "aug", Augmenter(use_codec=False))
    assert stats["format_or_length_problems"] == []
    rows = read_rows(tmp_path / "aug" / "augmented_manifest.jsonl", AudioRow)
    assert all(r.augmentation["effect"] for r in rows) and len(rows) == 32

    e1, e2, report = build_sets(rows, real_hours=None, seed=1, draws=50)
    assert all(r.valid for r in e1)
    assert Counter(r.meta["size"] for r in e1) == Counter(r.meta["size"] for r in e2)
    assert report["E2"]["invalid_fraction"] >= 0          # natural mix, not invalid-only
    overlap = {r.meta["clip_id"] for r in e1} & {r.meta["clip_id"] for r in e2}
    paths1 = {r.meta["clip_id"]: r.audio_path for r in e1}
    assert all(paths1[c] == next(r.audio_path for r in e2 if r.meta["clip_id"] == c) for c in overlap)

    # ratio cap: tiny real pool forces both sets to shrink equally
    e1s, e2s, rep = build_sets(rows, real_hours=0.01, seed=1, draws=20)
    assert rep["scale_applied"] < 1 and len(e1s) == len(e2s) < len(e1)
    assert rep["E1"]["hours"] <= 0.5 * 0.01 + 1e-9


def test_listening_sheet_roundtrip(validated, tmp_path):
    rows = read_rows(validated, AudioRow)
    sample = stratified_sample(rows, lambda r: "valid" if r.valid else "invalid", {"valid": 5, "invalid": 5})
    make_sheet(sample, tmp_path / "l" / "sheet.csv", tmp_path / "l" / "key.csv")
    with (tmp_path / "l" / "sheet.csv").open(encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    assert "valid" not in sheet[0]                       # blind
    for r in sheet:
        r["heard_correct_number"], r["understandable"] = "1", "1"
    with (tmp_path / "l" / "sheet.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    score = score_sheet(tmp_path / "l" / "sheet.csv", tmp_path / "l" / "key.csv")
    assert score["valid"]["correct_number"] == 5 and score["invalid"]["n"] == 5
