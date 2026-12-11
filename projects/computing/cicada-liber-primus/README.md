# cicada-liber-primus

The 56 unsolved pages of Cicada 3301's Liber Primus have resisted a large solving community since 2014. This folder holds about six hundred numbered rounds of attempts on them, each run under a rule fixed before it ran, with a planted control it had to find and a scrambled-ciphertext null any hit had to beat. Nothing decrypted; what remains is a measured description of what the cipher is not.

`docs/note.md` is the write-up: the doublet bound, the search table and the controls, each number from these scripts' logs.

## Method

A round states its hypothesis, its search, its positive control and its pass line before the run, then records the result beside them. `docs/ROUNDS.md` indexes every round and `docs/rounds/<NN0>-<NN9>.md` holds ten rounds a file. `docs/LEDGER.md` collects the results as a table of hypotheses, statistics, nulls and outcomes, and the three `docs/LEDGER-families` files cover the cipher families tested in bulk. Each script's filename carries the round item it implements.

## Layout

```
src/liber_primus/
  core/           the Gematria Primus, transcription parsing, the cipher-family search and doublet avoidance
  transcription/  a reading of the 75 page images, checked rune by rune against the community transcriptions
  statistics/     the text's measurable structure: doublets, coincidence at each lag, prime sums, word lengths
  plaintext/      the English corpora and word statistics a candidate plaintext is scored against
  keysearch/      key sources tried, from inside the puzzle and outside it, with their planted controls
  bounds/         cipher families excluded (additive keys, other ciphers), with the controls that bound each
  dwh/            page 56's hash against archived onion sites of 2014-16
  forensics/      the images, files, page geometry and line breaks 3301 released
  figures.py      the research figures, from the logs
data/             every input's URL, fetch date and sha256
docs/             the note, its figures, the round records, the ledgers and cited works
```

## AI use

The code was written and run by Claude Code, mostly on Anthropic's Claude Opus 5.5, with Claude Opus 5 and Claude Sonnet 5 in some November sessions. The agent proposed most rounds; I reviewed each round's rule before it ran. The note, the round write-ups, the ledgers and the accompanying post were drafted by Claude Opus 5.5 from the run logs. No model set a pass line after seeing its data or produced a number other than by running these scripts. I checked the reported numbers against the logs and am responsible for every claim.

## Data and licence

`data/manifest.yaml` lists every input with its URL, fetch date and sha256. The rune transcription is rtkd/iddqd at commit f2267b0, whose rune stream equals cicada-solvers/iddqd; neither repository carries a licence, so neither ships here: clone rtkd/iddqd at that commit into `dl/raw/iddqd/`. `src/liber_primus/transcription/` checks its rune stream against a reading of the page images. The page images, 3301's archived OutGuess payloads and the copyrighted books tried as keys are left out of the folder. Public-domain texts come from Project Gutenberg and Wikisource. The logs are not published; each script rewrites its own. Code is MIT; the ledgers and round records are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
```

Place each input under `dl/raw/` at the path its `data/manifest.yaml` entry gives (`path:` or `stored:`), then run a module by its dotted path under `src/`, starting with the solved pages' check, `uv run python -m liber_primus.transcription.reproduce_solved`. Logs go to `out/`, in the same package folders. Each script's docstring names its round and what it prints; most run in minutes, and the large key searches take hours on many cores.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

The Zenodo deposit of this release is to follow.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code and round records for: What the unsolved Liber Primus pages are not*. GitHub. https://github.com/barnabaskdr/centaur-renaissance/tree/main/projects/computing/cicada-liber-primus
