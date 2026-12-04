"""Run the frozen T13 coincidence test (probe.md "Cause battery"): how often an unrelated W2 step meets the eclipse.

The star's step is the search's two-visit rule (parquet_search.result) on its kept NEOWISE rows; the rate is the false-
positive run's evaluable G 10–14 stars flagged at that dmag or more. Args: FLAGGED_ZIP FP_DIR [SID]"""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

from neowise_collisions.search.parquet_search import DMAGS, result

WINDOW_YR = 2.0  # an unrelated step within a year either side of the eclipse
HIBERNATION_YR = 2.83  # WISE idle from 2011-02 until NEOWISE restarted in 2013-12
SPAN_YR = (59200 - 55200) / 365.25 - HIBERNATION_YR  # unTimely MJD 55200–59200 less the hibernation
LINE = 0.01


def main() -> None:
    """Print the star's step level, the field's flag fraction at it and the coincidence probability."""
    source = sys.argv[3] if len(sys.argv) > 3 else "6733428488637673984"  # another flagged sid for a dry run
    with zipfile.ZipFile(sys.argv[1]) as z:
        rows = [
            r
            for n in z.namelist()
            if n.endswith(".csv")
            for r in csv.DictReader(io.TextIOWrapper(z.open(n), encoding="utf-8"))
            if r["sid"] == source
        ]
    star = result(rows)
    top = max((d for d in DMAGS if star[str(d)]), default=None)
    print(
        f"T13 star: {star['exposures']} exposures, {star['visits']} visits; flags {[d for d in DMAGS if star[str(d)]]}"
    )
    if top is None:
        print("  → the star does not flag by the search's rule; untestable")
        return
    evaluable, hits = 0, 0
    for f in sorted(Path(sys.argv[2]).glob("b*.json")):
        for res in json.loads(f.read_text()).values():
            if res[str(DMAGS[0])] is None:
                continue
            evaluable += 1
            hits += any(res[str(d)] for d in DMAGS if d >= top)
    frac = hits / evaluable
    p = frac * WINDOW_YR / SPAN_YR
    print(
        f"  field: {hits} of {evaluable} evaluable stars flag at dmag ≥ {top} ({frac:.2e}); usable span {SPAN_YR:.2f} yr"
    )
    print(
        f"  coincidence probability {p:.2e} → {'unrelated step rejected' if p < LINE else 'unrelated step NOT rejected'}"
    )


if __name__ == "__main__":
    main()
