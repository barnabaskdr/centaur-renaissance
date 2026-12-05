# centaur-renaissance

[![ci](https://github.com/barnabaskdr/centaur-renaissance/actions/workflows/ci.yml/badge.svg)](https://github.com/barnabaskdr/centaur-renaissance/actions/workflows/ci.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Research projects I do with LLM agents. The agents do most of the searching, coding and running, and I choose the questions, make the judgement calls and sign off every result. A project is added here when its result is ready, and a preregistered one links its registration.

<!-- records: generated from records.json by .github/scripts/records.py -->
| Project | Question | Record |
|---|---|---|
| [dualist-hungary-electoral-violence](projects/dualist-hungary-electoral-violence/) | Where electoral violence was reported at Hungary's 1896 and 1905 elections, district by district, and what it tracked |  |
| [freshwater-radiocarbon-offsets](projects/freshwater-radiocarbon-offsets/) | Whether bone nitrogen isotopes can flag medieval European radiocarbon dates skewed old by a fish diet |  |
| [generational-amnesia-weather](projects/generational-amnesia-weather/) | Whether quiet spells of weather made Central Europe's hot summers look hotter in the record, 1500–1854 |  |
| [hungary-fireballs-meteorite-falls](projects/hungary-fireballs-meteorite-falls/) | Which fireballs the Hungarian press reported, 1870–1939, and whether witnesses' bearings place their end points |  |
| [offshore-wind-coastal-rain](projects/offshore-wind-coastal-rain/) | Whether offshore wind farms change rainfall on the coast beside them |  |
| [sunquakes-per-flare](projects/sunquakes-per-flare/) | Whether automated detectors can find the sunquakes some solar flares launch |  |
| [token-tax](projects/token-tax/) | What the same content costs in tokens in each of the 24 EU official languages, at input and output | [![OSF](https://img.shields.io/badge/OSF-10.17605%2FOSF.IO%2F5E9UJ-blue)](https://doi.org/10.17605/OSF.IO/5E9UJ) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24784052-1682d4)](https://doi.org/10.5281/zenodo.24784052) |
| [neowise-collision-afterglow-search](projects/neowise-collision-afterglow-search/) | Whether planetary collisions show as lasting infrared brightenings of Sun-like stars in NEOWISE | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24780128-1682d4)](https://doi.org/10.5281/zenodo.24780128) |
| [quebec-boreal-forest-ring-map](projects/quebec-boreal-forest-ring-map/) | Where Quebec's boreal forest rings sit, what ground lies under them and whether detectors can find them | [![OSF](https://img.shields.io/badge/OSF-osf.io%2Fywrp3-blue)](https://osf.io/ywrp3) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24842059-1682d4)](https://doi.org/10.5281/zenodo.24842059) |
<!-- /records -->

## Repository layout

Every project is one folder under `projects/` in the same shape (or, once a question has two approaches, one folder each under it), and `.github/scripts/check_project.py` holds each one to it in CI and before every commit.

```
projects/<project>/
  README.md          question, then Method, Layout, Reproduce, Data and licence, AI use, Citation
  CLAUDE.md          the coding agent's notes for this project
  PROTOCOL.md        the preregistered protocol, where there is one
  pyproject.toml     its own uv project and lock, so no project moves another's dependencies
  src/<package>/     the code, one subpackage per stage of the work
  steps/             numbered pipeline entry points, where the project has a pipeline
  data/  docs/       small tracked inputs, and method notes
  tests/
projects/common/     probe_common, small helpers the projects share
```

Run every command from inside the project folder, as its README's Reproduce section shows. Large data never enters git, and each project's README says where it is deposited.

## Moved

Projects sat at the repository root until 5 December 2026, the first released ones one level deeper, and the shared helpers were `kit/`. GitHub does not redirect a moved folder, so an older link to `main` maps as follows. The tagged releases keep their original paths.

| Old path | New path |
|---|---|
| `<project>/` at the root | `projects/<project>/` |
| `common/` | [`projects/common/`](projects/common/) |
| `boreal-forest-rings/boreal-forest-ring-map/` | [`projects/quebec-boreal-forest-ring-map/`](projects/quebec-boreal-forest-ring-map/) |
| `exoplanet-collision-afterglows/neowise-collisions/` | [`projects/neowise-collision-afterglow-search/`](projects/neowise-collision-afterglow-search/) |
| `kit/` (package `research_kit`) | [`projects/common/`](projects/common/) (package `probe_common`) |

## AI use

I do every project here with LLM coding agents, currently Claude Code on Anthropic's Claude Opus models. The agents search the literature and write and run the code. I choose the questions, read every script before it runs, make the judgement calls and am responsible for every result. Each project's README or protocol names the models it used and says where a model took part in data collection, analysis or writing, and where none did.

## Licence

Code is MIT ([LICENSE](LICENSE)). Each project's README gives the licence of its data and results. To cite the repository as a whole, use [CITATION.cff](CITATION.cff), and each project's README gives its own citation.
