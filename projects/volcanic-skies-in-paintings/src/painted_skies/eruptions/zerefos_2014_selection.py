"""Their selection read by our measure, frozen in probe.md before it runs: Zerefos et al. 2014's Table A1 Tate
works, dated by Tate's metadata, sky log R/G from clipseg_sky.py's mask, after-minus-before over pooled_eruptions.py's
six eruptions; fetch first with zerefos_agreement.py fetch A1_CSV DL_DIR.
Arguments: A1_CSV DL_DIR   (A1_CSV columns acc, year)"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from painted_skies.eruptions.pooled_eruptions import EVENTS
from painted_skies.eruptions.sunset_colour import perm_p, stat
from painted_skies.measure.clipseg_sky import MIN_FRAC, OUT, segmenter

MIN_AFTER, ALPHA = 10, 0.05


def main() -> None:
    """Measure each fetched work's sky and print per-eruption counts, the pooled contrast and its one-sided p."""
    dl = Path(sys.argv[2])
    with Path(sys.argv[1]).open() as fh:
        works = [r for r in csv.DictReader(fh) if (dl / f"{r['acc']}.jpg").exists()]
    segment = segmenter()
    data = []
    with (OUT / "zerefos2014_sky.jsonl").open("w") as f:
        for r in works:
            a, m = segment(dl / f"{r['acc']}.jpg")
            row = {"acc": r["acc"], "year": int(r["year"]), "frac": round(float(m.mean()), 4)}
            if row["frac"] >= MIN_FRAC:
                px = a[m].astype(float) + 1
                row["lrg"] = round(float(np.median(np.log(px[:, 0] / px[:, 1]))), 5)
                data.append((row["year"], row["lrg"]))
            f.write(json.dumps(row) + "\n")
    print(f"fetched {len(works)}, with a sky {len(data)}")
    groups = []
    for name, (before, after, _) in EVENTS.items():
        b = [v for y, v in data if before[0] <= y <= before[1]]
        a = [v for y, v in data if after[0] <= y <= after[1]]
        print(f"  {name}: before {len(b)}, after {len(a)}")
        if a and b:
            groups.append((np.array(a + b), len(a)))
    n_after = sum(k for _, k in groups)
    if n_after < MIN_AFTER:
        print(f"after-window works {n_after}: VOID (under {MIN_AFTER})")
        return
    p = perm_p(groups)
    print(f"after-window works {n_after}; after minus before {stat(groups):+.4f} log R/G, one-sided p {p:.4f} -> "
          f"{'SIGNAL IN THEIR 2014 PICKS' if p < ALPHA else 'NO SIGNAL IN THEIR 2014 PICKS'}")  # fmt: skip


if __name__ == "__main__":
    main()
