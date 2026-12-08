# volcanic-skies-in-paintings

Sunset skies in a few hundred hand-picked paintings look redder after large volcanic eruptions, and their red-to-green ratios have been used as a proxy for aerosol optical depth before instruments. This folder tests whether that holds in 9,936 dated landscapes on Wikidata, painted between 1773 and 1924, by measuring each painting's sky colour and comparing the three years after six large eruptions with the years before.

## Method

Each test's rule was written down, with its pass line, before it ran, and each script's docstring names its rule; the record shows the sky mask was refrozen twice after two failed mask checks, the second time tuned on the two sheets already used. The checks a cold read of the note asked for afterwards are kept apart in `referee_checks.py`, and the note labels them post hoc.

| Script | What it gives |
|---|---|
| `harvest.wikidata_landscapes`, `harvest.painting_creators`, `harvest.fetch` | Wikidata landscape paintings with a Commons image, their creators, and the 500 px thumbnails |
| `measure.clipseg_sky` | The sky mask (CLIPSeg, prompted "the sky") and its median log red-to-green ratio; `segformer_sky` is the first mask, which failed its check |
| `measure.sunset_classifier` | The zero-shot CLIP score that calls a landscape a sunset, and the date-blind sheet that fixed its cut |
| `eruptions.krakatau_rule`, `eruptions.within_painter`, `eruptions.pooled_eruptions` | The sunset-share rule at Krakatau, the within-painter rule, and the pooled rule over six eruptions with each painter's drift cancelled |
| `eruptions.sunset_colour` | The sky colour of landscapes the classifier calls sunsets |
| `eruptions.zerefos_agreement`, `eruptions.zerefos_table_signal`, `eruptions.zerefos_2014_selection` | Whether this measure ranks Zerefos et al.'s paintings as their own values do, the eruption signal inside their 2007 table, and their 2014 Tate selection read by this measure |
| `eruptions.referee_checks` | Post hoc checks: window variants, power, painter-level and eruption-stratified tests, intervals |
| `figures` | The note's figures, from the logged results |

## Layout

```
src/painted_skies/
  harvest/    Wikidata queries, creators and thumbnail fetch
  measure/    the sky masks and the sunset classifier
  eruptions/  the frozen eruption tests and the post hoc checks
  figures.py  the note's figures, from the logged results
data/manifest.yaml    every source's URL, checksum and fetch date
docs/literature.yaml  the works relied on
```

## AI use

Claude Code, Anthropic's coding agent, on its Claude Opus 5.5 model, wrote the analysis code, made the hand calls on the classifier and sky-mask sheets, and drafted the note under my direction. I checked every number and claim against the outputs. I am responsible for every claim.

## Data and licence

Paintings, genres and inception years come from Wikidata (CC0), queried on 23 and 24 November 2026, and the paintings' 500 px thumbnails from Wikimedia Commons, where each file keeps its own licence and the paintings are public domain by age. Eruption dates are from the Global Volcanism Program (Smithsonian Institution). Tate's collection metadata is CC0; its images were used for measurement only and are not redistributed. The model weights are openai/clip-vit-large-patch14 and CIDAS/clipseg-rd64-refined, at the revisions `data/manifest.yaml` names. Code is MIT; the result files are CC BY 4.0.

## Reproduce

From this folder, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen
uv run python -m painted_skies.harvest.wikidata_landscapes 1805 1830 data/landscapes-1805-1830.csv
uv run python -m painted_skies.harvest.fetch data/landscapes-1805-1830.csv landscapes-1805-1830
uv run python -m painted_skies.measure.clipseg_sky measure dl/landscapes-1805-1830
uv run python -m painted_skies.eruptions.pooled_eruptions
uv run python -m painted_skies.eruptions.referee_checks strata
uv run python -m painted_skies.figures
```

A fresh fetch needs no key, only the live Wikidata and Commons services, which rate-limit bursts, so it can differ from the logged one; the pooled test reads the harvests for all six eruption periods, so run the harvest for each of them. Each script's docstring gives its arguments.

<!-- records: generated from records.json by .github/scripts/records.py -->
## Record

| Output | Version | Public since | Link |
|---|---|---|---|
| Code release | 1.0.0 | 2026-12-06 | [10.5281/zenodo.24881178](https://doi.org/10.5281/zenodo.24881178) |

The latest code release is 1.0.0, [10.5281/zenodo.24881178](https://doi.org/10.5281/zenodo.24881178). A release is frozen and is what the paper and post cite; this folder carries later work on the same question, so a number here may differ from it until the next release.
<!-- /records -->

## Citation

Kádár, B. (2026). *Code, rules and logs for: Do painted skies redden after volcanic eruptions?* (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24881178
