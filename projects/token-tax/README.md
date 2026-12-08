# token-tax

What the same content costs in tokens, and so in money and context, in each of the 24 EU official languages against English, on current open and closed language models, at input and at output, hidden reasoning included.

## Method

The methods are in `PROTOCOL.md`, registered on OSF ([10.17605/OSF.IO/5E9UJ](https://doi.org/10.17605/OSF.IO/5E9UJ)) on 2026-11-26 before any measurement. Its Registration section says what a reader can check. Results are added here as each step is measured.

## Layout

```
src/token_tax/    shared code: corpus sampling, tokenisers, vendor counters, generation, spend budget, result store
steps/NN-slug/    one numbered step per run.py, writing only work/NN-slug/
  01-corpus           fix the sample of news, legal, parliamentary and encyclopaedic text
  02-fertility        count tokens with every open tokeniser at a recorded revision
  03-closed-count     count tokens with each closed vendor's own counting endpoint
  04-validate         replicate published fertility orderings from step 02's counts
  05-derive           ratios to English, context share and cost per document
  06-output-side      generate answers per language and record billed output
  07-render           the result tables and figures
  08-reasoning-side   hidden-reasoning tokens per language from clembench's request logs
data/             task prompts, model prices, the hand spot-check and the replication target
tests/            guards on the spend ledger and the steps' counting and joining
```

## Reproduce

```
uv sync
uv run steps/status.py                          # which steps have run
uv run steps/NN-slug/run.py                     # run one step
uv run steps/06-output-side/run.py --dry-run    # projected cost, sends nothing
uv run pytest
```

Steps 03 and 06 call the vendors' APIs and read their keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) from the environment. `CLAUDE.md` holds the step contract.

## Data and licence

Source texts keep their own licences (listed in `PROTOCOL.md#data`). The code is MIT and the results are CC BY 4.0.

## AI use

The code was written with Claude Code on Claude Opus 5 and 5.5, and every script was read before it ran. No generative AI produced the measurements, which are tokeniser and API calls, and no model scores, selects or interprets anything. The non-English task instructions were machine-drafted, as recorded per language in `data/tasks.yaml`. The full statement is `PROTOCOL.md#ai-use`.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Preregistration |  | 2026-11-26 | [10.17605/OSF.IO/5E9UJ](https://doi.org/10.17605/OSF.IO/5E9UJ) |
| Code release | 1.0.0 | 2026-12-03 | [10.5281/zenodo.24784052](https://doi.org/10.5281/zenodo.24784052) |

The latest code release is 1.0.0, [10.5281/zenodo.24784052](https://doi.org/10.5281/zenodo.24784052). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *token-tax: the token cost of the EU's official languages*. Preregistration, OSF, [10.17605/OSF.IO/5E9UJ](https://doi.org/10.17605/OSF.IO/5E9UJ).
