"""Command line for the Text Generator.

Examples
--------
  # Offline demo (no API key): 10 rows per group with templates
  python -m numasr.textgen generate --llm template --per-group 10 --out data/text_demo

  # Real run with Claude (after `ant auth login` or setting ANTHROPIC_API_KEY)
  python -m numasr.textgen generate --llm claude --out data/text

  # Import hand-written pairs (re-runnable; skips lines already imported)
  python -m numasr.textgen import data/claude_raw.jsonl --out data/text

  # Manual audit
  python -m numasr.textgen audit-sheet data/text/text_manifest.jsonl data/text/audit.csv
  python -m numasr.textgen audit-score data/text/audit.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Hebrew on Windows consoles
    parser = argparse.ArgumentParser(prog="python -m numasr.textgen")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate the checked text manifest")
    g.add_argument("--llm", choices=("claude", "template"), default="claude")
    g.add_argument("--model", default="claude-opus-5-5")
    g.add_argument("--out", type=Path, default=Path("data/text"))
    g.add_argument("--per-group", type=int, default=500)
    g.add_argument("--seed", type=int, default=2026)
    g.add_argument("--resume", action="store_true", help="continue an interrupted run")

    i = sub.add_parser("import", help="check and import hand-written raw pairs")
    i.add_argument("raw", type=Path, help="raw JSONL: number, style, gender, written, spoken")
    i.add_argument("--out", type=Path, default=Path("data/text"))

    a = sub.add_parser("audit-sheet", help="sample rows for manual audit")
    a.add_argument("manifest", type=Path)
    a.add_argument("out_csv", type=Path)
    a.add_argument("-n", type=int, default=100)

    s = sub.add_parser("audit-score", help="score a filled-in audit sheet")
    s.add_argument("csv", type=Path)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "generate":
        from numasr.textgen.llm import ClaudeLLM, TemplateLLM
        from numasr.textgen.pipeline import GenerationConfig, generate

        llm = ClaudeLLM(model=args.model) if args.llm == "claude" else TemplateLLM(args.seed)
        cfg = GenerationConfig(out_dir=args.out, per_group=args.per_group,
                               seed=args.seed, resume=args.resume)
        stats = generate(llm, cfg)
        for size, st in stats.items():
            print(f"{size:>10}: accepted={st.accepted} dropped={st.dropped} calls={st.llm_calls}")
        print(f"Output: {args.out.resolve()}")
    elif args.cmd == "import":
        from numasr.textgen.importer import import_raw

        res = import_raw(args.raw, args.out)
        print(f"new lines={res.new_lines} accepted={res.accepted} rejected={res.rejected} "
              f"(already imported, skipped={res.skipped_already_imported})")
        for d in res.rejected_examples:
            print(f"  REJECT {d.get('target', '')} {d.get('number')}: {', '.join(d['reasons'])}")
        stats = json.loads((args.out / "stats.json").read_text(encoding="utf-8"))
        for size, g in stats["groups"].items():
            print(f"{size:>10}: accepted={g['accepted']} rejected_attempts={g['rejected_attempts']} "
                  f"dropped_targets={g['dropped_targets']}")
    elif args.cmd == "audit-sheet":
        from numasr.textgen.audit import make_audit_sheet

        n = make_audit_sheet(args.manifest, args.out_csv, args.n)
        print(f"Wrote {n} rows to {args.out_csv}")
    elif args.cmd == "audit-score":
        from numasr.textgen.audit import repair_audit_sheet, score_audit_sheet

        fixed = repair_audit_sheet(args.csv)  # undo Excel's "2-10" -> "02-Oct"
        if fixed:
            print(f"Fixed {fixed} size labels that Excel had turned into dates")
        print(json.dumps(score_audit_sheet(args.csv), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
