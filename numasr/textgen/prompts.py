"""Prompts for the LLM step. Kept in one file so the report (Member 5) can
quote them exactly and so they are versioned with the code."""

from __future__ import annotations

from numasr.textgen.sampler import Target
from numasr.textgen.verbalize import preferred_form

PROMPT_VERSION = "1.0.0"

STYLE_DESCRIPTIONS = {
    "news": "a sentence from a Hebrew radio/TV news report (formal, factual)",
    "whatsapp": "a casual Hebrew WhatsApp voice-note message between friends or family",
    "call_center": "a sentence a Hebrew call-center agent or customer says on the phone",
    "lecture": "a sentence from a Hebrew university lecture or class (explanatory)",
}

SYSTEM_PROMPT = """\
You write natural Modern Hebrew sentences for a speech-recognition dataset.
Each request gives one whole counting number. You return the SAME sentence twice:

  written: the number as digits with no commas or other separators (e.g. 1250)
  spoken:  the number as Hebrew words, exactly as a native speaker says it

Hard rules:
- Exactly one number in the sentence: the given one. No other numbers, digits,
  number words, ordinals ("השני", "הראשון"), or words like "אחד"/"פעם" used as numbers.
- The number COUNTS things (people, items, minutes, kilometres, messages ...).
  Never money, prices, percentages, dates, years, clock times, phone/ID numbers,
  ages written as dates, decimals, fractions or ordinals.
- 5-20 words in the written sentence.
- The two sentences differ ONLY in how the number is written. Keep any prefix
  letter: written "ל-250" <-> spoken "למאתיים וחמישים"; written "ב-3" <-> spoken "בשלוש".
  When a prefix letter (ו ה ב כ ל מ ש) attaches to the digits, write it with a hyphen.
- Use correct gender agreement with the counted noun and the correct construct
  state (שני ילדים, שתי בנות, שלושה ילדים, שלוש בנות, שלושת אלפים).
- Plain Hebrew letters only: no niqqud, no English, no emoji.
"""


def user_prompt(target: Target, feedback: str | None = None) -> str:
    """Build the per-sentence request. `feedback` explains a failed attempt."""
    gender_word = "masculine" if target.gender == "m" else "feminine"
    lines = [
        f"Number: {target.number}",
        f"Register: {STYLE_DESCRIPTIONS[target.style]}",
        f"Counted noun gender: {gender_word}",
        f"Reference verbalization for a {gender_word} noun: "
        f"\"{preferred_form(target.number, target.gender)}\" "
        "(adjust only if a prefix letter or construct state requires it).",
    ]
    if feedback:
        lines.append(
            "Your previous attempt was rejected by an automatic check: "
            f"{feedback}. Write a new sentence that fixes this."
        )
    return "\n".join(lines)


# JSON schema enforced by the API's structured-output feature.
PAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "written": {"type": "string"},
        "spoken": {"type": "string"},
    },
    "required": ["written", "spoken"],
    "additionalProperties": False,
}
