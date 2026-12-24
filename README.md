# GenAI_2026: Targeted Synthetic Speech for Numbers in Small Hebrew ASR Models

This project tests whether targeted synthetic Hebrew speech helps a small streaming ASR model (Zipformer2-66M) recognize counting numbers from 2 to 9,999, without making general WER worse. The full specification is in `PROJECT_SPEC.txt`.

## Repository layout

```
numasr/
  scope.py          number scope (2-9,999) + size groups   - shared
  schema.py         JSONL row types (text / audio / test)  - shared
  normalizer/       Hebrew Number Normalizer               - Member 1, used by 2 and 4
  textgen/          text generator (written/spoken pairs)  - Member 1
tests/              pytest suite
docs/               API contract + per-member notes
```

Each member adds a sub-package next to these (for example `numasr/speech/` for Member 2) and imports the shared scope, schema and normalizer from here. Do not copy them.

## Quick start

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[llm,dev]"
pytest
python -m numasr.textgen generate --llm template --per-group 10 --out data/text_demo
```

Read these next: [docs/NORMALIZER_API.md](docs/NORMALIZER_API.md) and [docs/MEMBER1_TEXT_AND_NORMALIZER.md](docs/MEMBER1_TEXT_AND_NORMALIZER.md).
