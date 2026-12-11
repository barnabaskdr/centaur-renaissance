"""Roadmap #135: #134's 200 skipping controls searched with the skip search at one and at two windows, against the
highest line of #135's rerun (env LINE): the coverage of #131's and #135's no-hits for skipping keys.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.skip_window_coverage
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.planted_controls import skip_control_power as r129
from liber_primus.keysearch.planted_controls import skip_control_tail as r134
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

RUN, NEED = r129.RUN, 0.95


def _search(item: tuple) -> tuple[float, float]:
    ws.use(model=RUN.model)
    c, widx, _ = r129.trace(item=item, skip=True)
    k = np.asarray(ws.streams(family=item[1], texts=RUN.texts)[item[3]], dtype=np.int64)
    one, two = (
        sk.search_skip(family=item[1], c=c, widx=widx, k=k, excl=item[2], forms=RUN.forms, scale=1, windows=w)[0]
        for w in (1, 2)
    )
    return one, two


def main() -> None:
    """Search the skipping controls with one and two windows and report coverage against LINE."""
    line = float(os.environ["LINE"])
    items = r129.plan(seed=134, count=r134.COUNT)
    print(f"python {sys.version.split()[0]}; controls {len(items)}; line {line}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(_search, items))
    for item, (one, two) in zip(items, res, strict=True):
        print(
            f"   control {item[0]}: {item[1]} {item[3]} {item[5]} offset {item[4]}; one window {one:.3f}, two {two:.3f}"
        )
    for family in ("named", "text", "all"):
        rows = [r for item, r in zip(items, res, strict=True) if family in ("all", item[1])]
        one, two = (sum(r[w] > line for r in rows) / len(rows) for w in (0, 1))
        print(f"{family}: coverage one window {one:.2f}, two windows {two:.2f} of {len(rows)}")
    two = sum(r[1] > line for r in res) / len(res)
    print(f"two-window coverage {two:.3f}; at least {NEED}: {two >= NEED}")


if __name__ == "__main__":
    main()
