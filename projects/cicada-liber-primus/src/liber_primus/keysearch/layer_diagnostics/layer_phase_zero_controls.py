"""Roadmap #154, step 1: #150's 16 layer controls replanted at phase 0 and searched by tied_phase_layer.py's tied
search and #151's all-phase loop; then the tied search timed on the unsolved segments and their permuted copies for
the median and longest forward stream, projected linearly in stream length.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_diagnostics.layer_phase_zero_controls
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.layer_search import circumference_divinity_layer as r152
from liber_primus.keysearch.layer_search import layer_controls_blind as r151
from liber_primus.keysearch.layer_search import tied_phase_layer as r154
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.planted_controls import red_team_blind_test as r139
from liber_primus.keysearch.planted_controls import red_team_sign_layer as r150
from liber_primus.keysearch.shared_engines import whole_segment_search as ws
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

FORMS = tuple(r91.FORMS)
# #155 reruns this with BACK=8, the rescorer's slack; #154 ran with 0
BACK = int(os.environ.get("BACK", "0"))


def _tied(item: tuple) -> float:
    c, widx, held = r150.plant(item)
    sc, _ = r154.search_tied(
        family="text", c=c, widx=widx, k=held.astype(np.int64), excl=item[2], forms=FORMS, scale=1, windows=2, back=BACK
    )
    return sc


def _texts() -> list[tuple[np.ndarray, np.ndarray]]:
    rng, segs, out = np.random.default_rng(3301), lp.segments(), []
    for i in lp.UNSOLVED:
        c, widx = r100.whole(words=segs[i][0])
        if len(c) >= r91.HEAD:
            out.append((np.asarray(c), np.asarray(widx)))
            out += [(np.array(dshuffle(c=c, rng=rng), dtype=np.int64), np.asarray(widx)) for _ in range(ws.COPIES)]
    return out


def _time(name: str) -> float:
    ws.use(model="pooled")
    k = r152.bases()[name].astype(np.int64)
    t0 = time.time()
    for c, widx in _texts():
        r154.search_tied(family="text", c=c, widx=widx, k=k, excl=-1, forms=FORMS, scale=1, windows=2, back=BACK)
    return time.time() - t0


def main() -> None:
    """Run the phase-0 controls through both searches, then time the tied search."""
    items: list[tuple] = [(*i[:8], 0) for i in r150.plan(seed=150) if i[1] in r150.MECHANISMS[4:]]
    jobs = [(i, ph) for i in items for ph in range(len(i[1]))]
    print(f"python {sys.version.split()[0]}; controls {len(items)}; line {r139.LINE}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        tied = list(pool.map(_tied, items))
        loop = list(pool.map(r151._run, jobs))
    for mech in r154.LAYERS:
        rows = [
            (t, max(s for (i, _), s in zip(jobs, loop, strict=True) if i[0] == it[0]))
            for it, t in zip(items, tied, strict=True)
            if it[1] == mech
        ]
        for t, lo in rows:
            print(f"   {mech:13s} tied {t:.3f}, all-phase loop {lo:.3f}")
        found = sum(t > r139.LINE for t, _ in rows)
        print(
            f"{mech}: tied search {found} of {r139.EACH} above {r139.LINE}; found: {found >= r139.COVERED}", flush=True
        )
    b = r152.bases()
    names = sorted(b, key=lambda n: len(b[n]))
    med, big = names[len(names) // 2], names[-1]
    with ProcessPoolExecutor(max_workers=2) as pool:
        tm, tb = pool.map(_time, (med, big))
    slope = (tb - tm) / (len(b[big]) - len(b[med]))
    proj = sum(tm + slope * (len(v) - len(b[med])) for v in b.values())
    print(f"timing: {med} ({len(b[med]):,}) {tm:.0f} s; {big} ({len(b[big]):,}) {tb:.0f} s")
    print(f"projected one-worker total {proj / 60:.0f} min over {len(b)} streams")
    print(f"on {ws.WORKERS_GPU} workers about {proj / 60 / ws.WORKERS_GPU:.0f} min")


if __name__ == "__main__":
    main()
