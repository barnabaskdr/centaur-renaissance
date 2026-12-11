"""Roadmap #134: 200 skipping controls under #129's rule, each with the rank of its best aligned offset under the
candidate score (named: whole segment; text: the prefilter on runes 0-59 and on runes 60-119) and its skip
positions, to see whether early skips make the tail and whether a second prefilter window would catch it.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.skip_control_tail
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.planted_controls import skip_control_power as r129
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

RUN, COUNT, NEED = r129.RUN, 200, 98


def _rank(g: np.ndarray, at: int) -> int:
    return int((g > g[at : at + sk.SLACK + 1].max()).sum()) + 1


def _measure(item: tuple) -> tuple[int, int, list[int], int]:
    ws.use(model=RUN.model)
    c, widx, skips = r129.trace(item=item, skip=True)
    k = np.asarray(ws.streams(family=item[1], texts=RUN.texts)[item[3]], dtype=np.int64)
    a = _rank(g=sk.plain(family=item[1], c=c, widx=widx, k=k, form=item[5], excl=item[2]), at=item[4])
    if item[1] == "named":
        return a, 0, skips, 0
    p, _ = r100.whole(words=ws.plaintexts(model=RUN.model)[item[2]])
    w = slice(r99.PRE, 2 * r99.PRE)
    # rune 60 reads the key past window A's free runes and every skip up to and including its own
    at = item[4] + r99.PRE - int((p[: r99.PRE] == lp.F).sum()) + sum(t <= r99.PRE for t in skips)
    g = gs.scores(c=c[w], widx=widx[w], k=gs.key(k=k), form=item[5], offs=np.arange(len(k) - 3 * r99.PRE), excl=item[2])
    return a, _rank(g=g, at=at), skips, int((c[: r99.PRE] == lp.F).sum())


def main() -> None:
    """Rank each skipping control under both prefilter windows and summarise the tail."""
    items = r129.plan(seed=134, count=COUNT)
    print(f"python {sys.version.split()[0]}; controls {COUNT}; candidates {sk.CANDIDATES}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(_measure, items))
    for item, (a, b, skips, nf) in zip(items, res, strict=True):
        early = [t for t in skips if t < r99.PRE]
        print(
            f"   control {item[0]}: {item[1]} {item[3]} {item[5]} offset {item[4]}; rank A {a:,}, B {b:,}; "
            f"window-A skips {early}; window-A F {nf}"
        )
    for family in ("named", "text"):
        rows = [(a, b, s) for item, (a, b, s, _) in zip(items, res, strict=True) if item[1] == family]
        for name, part in (
            ("tail", [r for r in rows if r[0] > sk.CANDIDATES]),
            ("rest", [r for r in rows if r[0] <= sk.CANDIDATES]),
        ):
            first = [min(s, default=10_000) for _, _, s in part]
            count = [sum(t < r99.PRE for t in s) for _, _, s in part]
            print(
                f"{family} {name}: {len(part)}; median first skip {np.median(first) if part else 'n/a'}; "
                f"mean window-A skips {np.mean(count) if part else float('nan'):.2f}"
            )
    text = [r for item, r in zip(items, res, strict=True) if item[1] == "text"]
    alone = sum(a <= sk.CANDIDATES for a, _, _, _ in text)
    both = sum(min(a, b) <= sk.CANDIDATES for a, b, _, _ in text)
    print(
        f"text inside the top {sk.CANDIDATES}: window A {alone} of {len(text)}, A or B {both}; "
        f"two windows enough: {both >= NEED and alone < NEED}"
    )


if __name__ == "__main__":
    main()
