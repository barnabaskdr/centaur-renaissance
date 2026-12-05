# CLAUDE.md

## Commands

```
uv sync
uv sync --group plots
uv run ruff check . && uv run ruff format .
uv run ty check .
uv run pytest
uv run steps/status.py
uv run steps/NN-slug/run.py
uv run steps/06-output-side/run.py --dry-run   # projected cost, sends nothing
```

## The step contract

A step is `steps/NN-slug/run.py` with `main()`, writing to `work/NN-slug/`. A step is complete when its output exists, and there are no marker files, state store, scheduler or DAG. Steps are deterministic and re-runnable, and sampling records its seed.

Each output records measurement date, model/tokeniser revision SHAs, price date for money figures, item counts, automatic versus hand-scored quantities, wall-clock runtime, and GPU model/hours where used. Cost and throughput claims must retain their hardware and runtime evidence.

## House rules

- `PROTOCOL.md` changes only under `## Deviations` once registered.
- Corpora live in `refdata/sources/` and outputs in `work/`, both gitignored. Step 01's `manifest.sha256` is registered, so never rebuild it with a changed seed, source or selection rule after registration.
- API keys come only from the environment: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`. A closed model without its key is recorded as absent.
- Never `git add -A`, since this repository is public or becomes public.
