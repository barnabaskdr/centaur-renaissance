# centaur-renaissance

Research projects I do with LLM agents. The agents do most of the searching, coding and running, and I choose the questions, make the judgement calls and sign off every result. A project is added here when its result is ready, and a preregistered one links its registration.

| Project | Question | Method |
|---|---|---|
| [token-tax](token-tax/) | What the same content costs in tokens in each of the 24 EU official languages, at input and output | [PROTOCOL.md](token-tax/PROTOCOL.md) |
| [boreal-forest-rings](boreal-forest-rings/boreal-forest-ring-map/) | Where Quebec's boreal forest rings sit, what ground lies under them and whether detectors can find them | [README](boreal-forest-rings/boreal-forest-ring-map/README.md) |
| [exoplanet-collision-afterglows](exoplanet-collision-afterglows/neowise-collisions/) | Whether planetary collisions show as lasting infrared brightenings of Sun-like stars in NEOWISE | [README](exoplanet-collision-afterglows/neowise-collisions/README.md) |

## Layout

Each project is a self-contained folder with its own README, and its own `pyproject.toml` and `uv.lock` where it has code. A preregistered project also has a `PROTOCOL.md`. Run every command from inside the project folder.

## AI use

I do every project here with LLM coding agents, currently Claude Code on Anthropic's Claude Opus models. The agents search the literature and write and run the code. I choose the questions, read every script before it runs, make the judgement calls and am responsible for every result. Each project's README or protocol names the models it used and says where a model took part in data collection, analysis or writing, and where none did.

## Licence

Code is MIT ([LICENSE](LICENSE)). Each project's README gives the licence of its data and results.
