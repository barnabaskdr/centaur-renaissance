"""Rerun the net-benefit corners and the coexistence geometry with G taken from Hungarian grower-level GM-free maize
premia (probe.md, amendment 2026-12-05c). Quotes are EUR/t passed on the command line; none keeps the export bound.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.grower_premium [EUR_T ...]
"""

import contextlib
import runpy
import statistics
import sys
from pathlib import Path

import yaml


def main() -> None:
    """Write data/inputs.yaml's G from the quotes into a scratch copy and rerun both scripts against it."""
    quotes = [float(q) for q in sys.argv[1:]]
    inp = yaml.safe_load(Path("data/inputs.yaml").read_text(encoding="utf-8"))
    if quotes:
        g = {"low": min(quotes), "central": statistics.median(quotes), "high": max(quotes)}
        inp["gmo_free_premium_eur_t"].update(g)
        print(f"grower quotes {quotes} -> G {g}")
    else:
        print("no grower quote: G stays the export bound", inp["gmo_free_premium_eur_t"])
    scratch = Path("work/grower_premium")
    (scratch / "data").mkdir(parents=True, exist_ok=True)
    (scratch / "data/inputs.yaml").write_text(yaml.safe_dump(inp, allow_unicode=True), encoding="utf-8")
    for module in ("gmo_ban.net_benefit", "gmo_ban.coexistence_geometry"):
        print(f"\n== {module}")
        with contextlib.chdir(scratch):
            runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
