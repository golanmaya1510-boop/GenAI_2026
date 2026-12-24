"""The Text Generator pipeline: targets -> LLM -> checks -> manifest.

    for each size group:
        while accepted < quota:
            target = next number/style/gender from the sampler
            try the LLM up to 1 + max_retries times (feedback = failure reason)
            accepted -> append TextRow to text_manifest.jsonl (immediately)
            failed   -> append to drops.jsonl
    write stats.json  (accepted / dropped / retries / reasons, per group)

Rows are written as soon as they are accepted, so a crash or Ctrl-C loses
nothing and `resume=True` continues from the existing manifest.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from numasr.normalizer import NORMALIZER_VERSION, NumberNormalizer
from numasr.schema import TextRow, iter_jsonl, write_jsonl
from numasr.scope import SIZE_LABELS
from numasr.textgen.checks import check_pair
from numasr.textgen.llm import LLMError, SentencePairLLM
from numasr.textgen.prompts import PROMPT_VERSION
from numasr.textgen.sampler import iter_targets

log = logging.getLogger(__name__)

MANIFEST_NAME = "text_manifest.jsonl"
DROPS_NAME = "drops.jsonl"
STATS_NAME = "stats.json"


@dataclass
class GenerationConfig:
    out_dir: Path
    per_group: int = 500            # spec: 500 accepted sentences per size group
    max_retries: int = 2            # spec: retry failures up to twice
    seed: int = 2026
    max_targets_factor: float = 3.0  # give up on a group after quota*factor targets
    require_num2words: bool = True
    resume: bool = False
    groups: tuple[str, ...] = SIZE_LABELS


@dataclass
class GroupStats:
    accepted: int = 0
    dropped: int = 0
    targets_tried: int = 0
    llm_calls: int = 0
    accepted_after_retry: int = 0
    reasons: Counter = field(default_factory=Counter)   # every failed attempt
    styles: Counter = field(default_factory=Counter)    # accepted rows
    genders: Counter = field(default_factory=Counter)   # accepted rows


def generate(llm: SentencePairLLM, cfg: GenerationConfig) -> dict[str, GroupStats]:
    """Run the full generation and return per-group statistics."""
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest, drops = out / MANIFEST_NAME, out / DROPS_NAME
    normalizer = NumberNormalizer()

    seen: set[str] = set()
    stats: dict[str, GroupStats] = defaultdict(GroupStats)
    next_id = 1
    if cfg.resume and manifest.exists():
        for row in iter_jsonl(manifest):
            seen.add(" ".join(row["written"].split()))
            stats[row["size"]].accepted += 1
            stats[row["size"]].styles[row["style"]] += 1
            stats[row["size"]].genders[row.get("meta", {}).get("gender", "?")] += 1
            next_id = max(next_id, int(row["id"].split("_")[1]) + 1)
        log.info("Resuming: %d rows already in %s", len(seen), manifest)
    else:
        manifest.write_text("", encoding="utf-8")
        drops.write_text("", encoding="utf-8")

    for size in cfg.groups:
        st = stats[size]
        # A resumed run uses a fresh (still recorded) seed so it does not
        # replay the targets of the first run.
        targets = iter_targets(size, cfg.seed + st.accepted)
        limit = int(cfg.per_group * cfg.max_targets_factor)
        while st.accepted < cfg.per_group and st.targets_tried < limit:
            target = next(targets)
            st.targets_tried += 1
            feedback: str | None = None
            failures: list[dict] = []
            for attempt in range(cfg.max_retries + 1):
                st.llm_calls += 1
                try:
                    pair = llm.generate(target, feedback)
                    reasons = check_pair(target, pair["written"], pair["spoken"], normalizer,
                                         seen, cfg.require_num2words)
                except LLMError as exc:
                    pair, reasons = {}, [f"llm_error: {exc}"]
                if not reasons:
                    row = TextRow(
                        id=f"txt_{next_id:05d}", number=target.number, size=size,
                        style=target.style, written=pair["written"], spoken=pair["spoken"],
                        meta={"gender": target.gender, "attempt": attempt + 1,
                              "llm": llm.name, "prompt_version": PROMPT_VERSION,
                              "normalizer_version": NORMALIZER_VERSION},
                    )
                    row.validate()
                    write_jsonl(manifest, [row], append=True)
                    seen.add(" ".join(row.written.split()))
                    next_id += 1
                    st.accepted += 1
                    st.accepted_after_retry += attempt > 0
                    st.styles[target.style] += 1
                    st.genders[target.gender] += 1
                    break
                st.reasons.update(r.split(":")[0] for r in reasons)
                failures.append({"attempt": attempt + 1, **pair, "reasons": reasons})
                feedback = ", ".join(reasons)
            else:  # all attempts failed -> log and drop (spec)
                st.dropped += 1
                write_jsonl(drops, [{**asdict(target), "failures": failures}], append=True)
        if st.accepted < cfg.per_group:
            log.warning("Group %s stopped at %d/%d accepted (target limit reached)",
                        size, st.accepted, cfg.per_group)
        log.info("Group %s: %d accepted, %d dropped, %d LLM calls",
                 size, st.accepted, st.dropped, st.llm_calls)

    write_stats(out / STATS_NAME, stats, llm.name)
    return dict(stats)


def write_stats(path: Path, stats: dict[str, GroupStats], llm_name: str) -> None:
    """Save the audit/drop statistics the report needs."""
    data = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "llm": llm_name,
        "prompt_version": PROMPT_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "groups": {
            size: {
                "accepted": s.accepted,
                "dropped": s.dropped,
                "targets_tried": s.targets_tried,
                "llm_calls": s.llm_calls,
                "accepted_after_retry": s.accepted_after_retry,
                "drop_rate": round(s.dropped / s.targets_tried, 4) if s.targets_tried else 0.0,
                "failure_reasons": dict(s.reasons.most_common()),
                "styles": dict(s.styles),
                "genders": dict(s.genders),
            }
            for size, s in stats.items()
        },
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
