"""Roadmap #132: where #129's 40 skipping controls rank under the skip search's candidate score, taking the best of the
planted offset and the SLACK offsets after it, and the skip search's power and time at five list lengths.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.skip_control_list_rank
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.planted_controls import skip_control_power as r129
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

RUN, SCALES, NEED, LINE = r129.RUN, (1, 2, 4, 8, 16), 39, -4.869


def _measure(item: tuple) -> tuple[int, list[tuple[float, str, float]]]:
    ws.use(model=RUN.model)
    c, widx, _ = r129.encipher(item=item, skip=True)
    k = np.asarray(ws.streams(family=item[1], texts=RUN.texts)[item[3]], dtype=np.int64)
    g = sk.plain(family=item[1], c=c, widx=widx, k=k, form=item[5], excl=item[2])
    rank = int((g > g[item[4] : item[4] + sk.SLACK + 1].max()).sum()) + 1
    runs = []
    for s in SCALES:
        t = time.perf_counter()
        sc, desc = sk.search_skip(
            family=item[1], c=c, widx=widx, k=k, excl=item[2], forms=RUN.forms, scale=s, windows=1
        )
        runs.append((sc, desc, time.perf_counter() - t))
    return rank, runs


def main() -> None:
    """Rank the skip controls under the candidate score and report power and time per list length."""
    items = r129.plan(seed=129, count=r129.CONTROLS)
    print(f"python {sys.version.split()[0]}; controls {len(items)}; scales {SCALES}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(_measure, items))
    for item, (rank, runs) in zip(items, res, strict=True):
        print(
            f"   control {item[0]}: {item[1]} {item[3]} {item[5]} offset {item[4]}; rank {rank:,}; "
            + "; ".join(f"x{s} {sc:.3f}" for s, (sc, _, _) in zip(SCALES, runs, strict=True))
        )
    chosen = None
    for j, s in enumerate(SCALES):
        inside = sum(rank <= sk.CANDIDATES * s for rank, _ in res)
        above = sum(runs[j][0] > LINE for _, runs in res)
        secs = np.mean([runs[j][2] for _, runs in res])
        print(
            f"list {sk.CANDIDATES * s}: inside {inside} of {len(items)}; above #130's line {above}; "
            f"{secs:.2f} s per search"
        )
        if chosen is None and inside >= NEED:
            chosen = s
    print(f"smallest scale with {NEED} inside: {chosen}; longer list enough: {chosen is not None and chosen <= 4}")


if __name__ == "__main__":
    main()
