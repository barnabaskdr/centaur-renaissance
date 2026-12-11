"""Check the Szeőke 5/12.5/20% corn-borer loss bracket and the 0.0958 cap share against Hungarian field figures
(probe.md, frozen 2026-12-10e).
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.ecb_loss_check FIGURES_CSV
(columns: source,year,low_pct,high_pct,basis,seen_before; one row per independent study, percent grain-yield loss)
"""

import csv
import statistics
import sys

BRACKET = (5.0, 20.0)
CAP_PCT = 9.58
CAP_BAND = (CAP_PCT / 1.5, CAP_PCT * 1.5)
MIN_SOURCES = 2


def verdict(*, centrals: list[float]) -> str:
    """Return the bracket and cap verdicts for a list of per-source central losses."""
    if len(centrals) < MIN_SOURCES:
        return f"void: {len(centrals)} sources, fewer than {MIN_SOURCES}"
    m = statistics.median(centrals)
    side = "agrees" if BRACKET[0] <= m <= BRACKET[1] else ("low" if m < BRACKET[0] else "high")
    cap = "agrees" if CAP_BAND[0] <= m <= CAP_BAND[1] else "disagrees"
    return f"median {m:.1f}%: bracket {side}, cap {cap} (band {CAP_BAND[0]:.1f}-{CAP_BAND[1]:.1f}%)"


def main() -> None:
    """Print each source's central loss and the verdict with and without sources seen before the freeze."""
    with open(sys.argv[1], encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["basis"] == "grain"]
    centrals = [((float(r["low_pct"]) + float(r["high_pct"])) / 2, r["seen_before"] == "no") for r in rows]
    for r, (c, _) in zip(rows, centrals, strict=True):
        print(f"{r['source']} {r['year']}: {r['low_pct']}-{r['high_pct']}% central {c:.1f}%")
    print("all:", verdict(centrals=[c for c, _ in centrals]))
    print("unseen only:", verdict(centrals=[c for c, unseen in centrals if unseen]))


if __name__ == "__main__":
    main()
