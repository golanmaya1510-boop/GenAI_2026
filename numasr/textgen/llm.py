"""LLM back-ends behind one tiny interface, so the pipeline never depends on a
specific provider and tests run offline.

    class SentencePairLLM(Protocol):
        name: str
        def generate(self, target, feedback=None) -> dict  # {"written", "spoken"}

Implementations
---------------
ClaudeLLM    real generation through the Anthropic API (needs credentials).
TemplateLLM  offline, deterministic templates + num2words. For tests, demos
             in class without internet, and for checking the pipeline end to
             end. NOT a substitute for real data (sentences are repetitive).
"""

from __future__ import annotations

import json
import random
from typing import Protocol

from numasr.textgen.prompts import PAIR_SCHEMA, SYSTEM_PROMPT, user_prompt
from numasr.textgen.sampler import Target
from numasr.textgen.verbalize import preferred_form


class LLMError(RuntimeError):
    """The model could not produce a usable answer (refusal, bad JSON...)."""


class SentencePairLLM(Protocol):
    name: str

    def generate(self, target: Target, feedback: str | None = None) -> dict[str, str]:
        ...


# --------------------------------------------------------------------------- #
# Claude (Anthropic API)
# --------------------------------------------------------------------------- #
class ClaudeLLM:
    """Generates pairs with Claude using structured JSON output.

    Credentials: run `ant auth login` once, or set ANTHROPIC_API_KEY.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low") -> None:
        import anthropic  # imported lazily: tests and TemplateLLM don't need it

        self._anthropic = anthropic
        self._client = anthropic.Anthropic()  # SDK retries 429/5xx itself
        self.model = model
        self.effort = effort  # short creative task: "low" keeps cost/latency down
        self.name = f"anthropic:{model}"

    def generate(self, target: Target, feedback: str | None = None) -> dict[str, str]:
        try:
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=4000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt(target, feedback)}],
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": PAIR_SCHEMA},
                },
                # If a safety classifier declines, retry on a fallback model
                # inside the same call instead of losing the sentence.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except self._anthropic.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
        except self._anthropic.APIConnectionError as exc:
            raise LLMError(f"connection error: {exc}") from exc

        if response.stop_reason == "refusal":
            raise LLMError("model refused")
        if response.stop_reason == "max_tokens":
            raise LLMError("answer truncated (max_tokens)")
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(f"invalid JSON: {text[:80]!r}") from exc
        return {"written": data["written"].strip(), "spoken": data["spoken"].strip()}


# --------------------------------------------------------------------------- #
# Offline templates
# --------------------------------------------------------------------------- #
# {N} is replaced by the number; every template has 5-20 words around it.
_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "news": {
        "m": ("לפי הדיווח הגיעו {N} מתנדבים לאירוע במרכז העיר",
              "בסוף השבוע נרשמו {N} מקרים חדשים במחוז הצפון"),
        "f": ("הוועדה אישרה הבוקר {N} תוכניות בנייה חדשות בעיר",
              "המשטרה פתחה בשבוע האחרון {N} חקירות נגד נהגים"),
    },
    "whatsapp": {
        "m": ("היי, תביא בבקשה {N} כיסאות למסיבה של מחר",
              "אחי יש פה {N} אנשים בתור, אני אאחר קצת"),
        "f": ("שלחתי לך כבר {N} הודעות ואת לא עונה",
              "נשארו לי עוד {N} דקות ואני אצלך, תחכי"),
    },
    "call_center": {
        "m": ("אני רואה במערכת {N} חיובים על החשבון שלך החודש",
              "יש לנו כרגע {N} נציגים זמינים, אנא המתינו על הקו"),
        "f": ("המערכת מראה {N} פניות פתוחות על שמך כרגע",
              "זמן ההמתנה המשוער הוא {N} דקות, תודה על הסבלנות"),
    },
    "lecture": {
        "m": ("בניסוי הזה השתתפו {N} סטודנטים משתי פקולטות שונות",
              "כפי שראינו בשיעור הקודם, המודל כולל {N} פרמטרים"),
        "f": ("במאמר הזה החוקרים ניתחו {N} שאלות מתוך הסקר",
              "בתרגיל הבית תצטרכו לפתור {N} בעיות לפני יום חמישי"),
    },
}


class TemplateLLM:
    """Offline stand-in for an LLM (deterministic given the seed)."""

    name = "template:offline"

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def generate(self, target: Target, feedback: str | None = None) -> dict[str, str]:
        template = self._rng.choice(_TEMPLATES[target.style][target.gender])
        return {
            "written": template.replace("{N}", str(target.number)),
            "spoken": template.replace("{N}", preferred_form(target.number, target.gender)),
        }
