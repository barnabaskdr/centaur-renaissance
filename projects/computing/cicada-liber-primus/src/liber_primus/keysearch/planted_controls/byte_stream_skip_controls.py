"""Roadmap #136: 40 skipping controls planted in #124's artefact byte streams, searched with the two-window skip search
at candidate scales 4 and 16, against #124's highest line raised by #130's null rise: the power an artefact rerun
with the skip search would have, and its cost per search.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.byte_stream_skip_controls
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.planted_controls import skip_control_power as r129
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

RUN, SCALES, COUNT, NEED = r129.RUN, (4, 16), 40, 0.9
# #124's highest line, -4.953, plus the 0.119 that skips raised #130's null maxima
LINE = -4.953 + 0.119


def _search(item: tuple) -> list[tuple[float, float]]:
    ws.use(model=RUN.model)
    c, widx, _ = r129.trace(item=item, skip=True)
    k = np.asarray(ws.streams(family=item[1], texts=item[8])[item[3]], dtype=np.int64)
    out = []
    for scale in SCALES:
        t0 = time.perf_counter()
        sc = sk.search_skip(family=item[1], c=c, widx=widx, k=k, excl=item[2], forms=RUN.forms, scale=scale, windows=2)
        out.append((sc[0], time.perf_counter() - t0))
    return out


def main() -> None:
    """Search the skip controls at each scale and report coverage against the line and timing."""
    items = [i for i in r129.plan(seed=136, count=2 * COUNT, texts="artefacts") if i[1] == "text"]
    print(f"python {sys.version.split()[0]}; controls {len(items)}; line {LINE:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(_search, items))
    for item, row in zip(items, res, strict=True):
        cells = "; ".join(f"scale {s} {sc:.3f} in {dt:.1f} s" for s, (sc, dt) in zip(SCALES, row, strict=True))
        print(f"   control {item[0]}: {item[3]} {item[5]} offset {item[4]}; {cells}")
    for j, scale in enumerate(SCALES):
        share = sum(r[j][0] > LINE for r in res) / len(res)
        secs = float(np.median([r[j][1] for r in res]))
        print(
            f"scale {scale}: coverage {share:.2f} of {len(res)}; median {secs:.1f} s; at least {NEED}: {share >= NEED}"
        )


if __name__ == "__main__":
    main()
