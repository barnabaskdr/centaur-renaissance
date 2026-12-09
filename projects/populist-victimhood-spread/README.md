# populist-victimhood-spread

Some populist leaders cast the national majority as the victim of marginalised groups and of the elites said to serve them, a strategy called hijacked victimhood. This folder measures how often six leaders' speeches (Orbán, Trump, Erdoğan, Putin, Bolsonaro and Modi, 1,636 in all) use it, with a language model coding each speech under a strict and a broad codebook, and checks the coder against German manifesto codes, the source paper's cited speeches, name masking and a second model.

## Method

Each validation step and its pass line was frozen, dated, before its labels were drawn, except two the paper names; the six-leader comparison was set one leader at a time, without preregistration, and each script's docstring names its rule. The checks a cold read asked for afterwards are kept apart in `checks/referee.py` and are labelled post hoc in the paper. No human has coded these speeches, so every share is one model's reading.

| Script | What it gives |
|---|---|
| `sources/` | The speech indexes and fetches for each leader, and the 28 speeches the source paper cites, from the live sites and the Wayback Machine |
| `coding/code_llm.py`, `coding/qwen_agree.py`, `coding/alpha.py` | The Claude and Qwen coders, their score against Voit et al.'s manifesto codes and the source paper's speeches, their agreement with each other, and Krippendorff's alpha |
| `census/` | The seeded samples per leader, coded under the strict and broad codebooks, with the frozen variation, trend and level tests against Orbán |
| `checks/` | The precision and recall reads, the diffusion power check, the translation and speech-level borrowing tests, the event-type check and the victimiser-type check |
| `checks/referee.py` | Post hoc checks: names masked, the Orbán footer cut, 2019-20 alone, Trump split by term |
| `paper_table.py`, `figures.py` | The six-leader table and the paper's figure, from the kept label files |

## Layout

```
src/hijacked_victimhood/
  sources/  indexes and fetches of the speech archives
  coding/   the model coders, their validation and agreement
  census/   the per-leader samples and frozen tests
  checks/   precision, recall, borrowing and post hoc checks
data/       the two hand precision reads and data/manifest.yaml (each input's URL, sha256 and fetch date)
docs/       docs/literature.yaml, the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, ran two models here. Claude Sonnet 5.5 coded every speech under both codebooks. Claude Opus 5.5 drafted the codebooks from the source paper, made the precision and recall reads, wrote the analysis code and drafted the paper. Qwen3.8-27B, run locally, gave the second-family agreement check. I designed the study, chose each step and checked every fact and number against the logged outputs. The model's labels cannot be regenerated exactly, but the kept labels, code and logs reproduce every statistic. I am responsible for every claim.

## Data and licence

Speeches come from abouthungary.hu, the American Presidency Project (presidency.ucsb.edu), gov.br/planalto, tccb.gov.tr, en.kremlin.ru and pmindia.gov.in, the archived ones through the Wayback Machine. Voit et al.'s coded manifesto passages are at osf.io/hc9rv (CC BY 4.0). Kremlin transcripts are reused under CC BY 4.0 and Planalto pages are published under CC BY-ND 3.0 (Atribuição-SemDerivações). American Presidency Project texts stay under its terms, so the deposit holds only identifiers, dates and lengths of speeches, not their text. `data/manifest.yaml` lists each input with its URL, checksum and fetch date. Code is MIT; the result files are CC BY 4.0.

## Reproduce

Put the Zenodo deposit's label files, logs and capture lists into `out/` and `dl/` in this folder, then, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m hijacked_victimhood.paper_table
uv run python -m hijacked_victimhood.coding.alpha
uv run python -m hijacked_victimhood.checks.referee score
uv run python -m hijacked_victimhood.figures
```

A fresh run starts from `sources/` and then `census/`; the coders need the `claude` command-line tool signed in, and the Qwen checks need Apple Silicon with the MLX weights `coding/code_llm.py` loads. The archives are live services and the Wayback Machine changes, so a fresh fetch can differ from the logged one. Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

The Zenodo deposit of this release is to follow.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: Who is to blame? Hijacked victimhood in six populist leaders' speeches* (1.0.0). Zenodo. DOI to follow.
