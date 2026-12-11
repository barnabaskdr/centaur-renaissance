# hungary-gm-crops-net-benefit

Hungary has opted out of growing MON 810, an insect-resistant GM maize, and its constitution ties health to agriculture free of genetically modified organisms. This folder tests whether growing the maize would pay a Hungarian farmer, by setting the yield it saves from the European corn borer against the seed premium, the premium GM-free grain may earn and the cost of keeping GM and conventional maize apart.

## Method

The per-hectare decision rule was written before Hungarian loss data were read. Later passes replaced two inputs (the corn-borer loss, then the GM-free premium) after inconclusive results, each frozen before its new data were read; the paper records these amendments. The coexistence rerun was frozen before the act and decree were read, and its corrected refuge rule was written after that output was read, so it is exploratory. The EU-wide comparison with Park et al.'s margins is also exploratory.

| Script | What it gives |
|---|---|
| `net_benefit` | The rule's net benefit per hectare at its pessimistic and optimistic corners, and the break-even premium |
| `referee_reruns` | Reruns with a higher seed premium, Great Plain yields, and refuge and buffer costs as first frozen |
| `coexistence_geometry` | The corrected refuge and 400 m buffer cost for 20, 50 and 100 ha fields |
| `grower_premium` | The same corners with any grower-level premium quotes given on the command line |
| `export_price_premium` | The export-price gap, Hungarian maize sold to Austria and Germany against other EU buyers, used as an upper bound on the premium |
| `eu_break_even`, `eu_park_2011_test` | The corn-borer loss at which Bt maize breaks even in each opt-out member state, and the forgone income on Park et al.'s margins |
| `gene_edited_traits` | The gross gain per hectare of avoided average-year loss for gene-edited traits |
| `figures` | The paper's figure of net benefit against the premium |

## Layout

```
src/gmo_ban/          the scripts above
data/inputs.yaml      the rule's inputs, each with its source
data/manifest.yaml    every source's URL, fetch date and sha256
docs/literature.yaml  the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5 models, wrote the analysis code, searched for and read sources and drafted the paper under my direction. I checked every fact and number against its source, and I am responsible for every claim.

## Data and licence

Yields and areas are from the Hungarian Central Statistical Office (KSH STADAT), producer prices and EU maize area and yield from Eurostat, and Hungarian maize exports by partner from Eurostat Comext. The loss comes from Szeőke (2019) and a manufacturer's 2021 trial series; the seed premium is from Riesgo et al. (2012) and the margins in the EU comparison are from Park et al. (2011); the gene-edited product tables are from Lukasiewicz and Smulders (2026), CC BY. `data/manifest.yaml` lists each source with its URL and sha256. Code is MIT; the inputs, logs and result files in the Zenodo deposit are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m gmo_ban.net_benefit
uv run python -m gmo_ban.coexistence_geometry
uv run python -m gmo_ban.grower_premium
uv run python -m gmo_ban.figures
```

These four read only `data/inputs.yaml`; `grower_premium` takes optional EUR/t quotes as arguments. `referee_reruns`, `export_price_premium`, `eu_break_even`, `eu_park_2011_test` and `gene_edited_traits` read the fetched Eurostat, Comext and KSH files listed in `data/manifest.yaml`, which a fresh fetch must restore into `dl/fetched/` beside `src/`; the Eurostat and Comext APIs need no key.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

The Zenodo deposit of this release is to follow.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: A break-even GM-free premium for Bt maize in Hungary* (1.0.0). Zenodo. DOI to follow.
