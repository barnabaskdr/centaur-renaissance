"""Roadmap #125: 20 controls planted in #124's artefact byte streams, searched as #124 searched, with the planted
offset's rank in the 60-rune prefilter beside the top list's size; at least 18 of 20 must clear #124's highest line.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.artefact_byte_controls
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

RUN = ws.Run(model="pooled", texts="artefacts", forms=tuple(r91.FORMS), negate=False, label="byte power", gpu=True)
LINE, CONTROLS, PASS = -4.953, 20, 18


def _rank(item: tuple) -> tuple[int, int]:
    _, _, _, seg, kname, off, form, woff, wname = item
    ws.use(model=RUN.model)
    k, named = ws.streams(family="text", texts=RUN.texts)[kname].astype(np.int64), r95.streams()
    p, widx = r100.whole(words=ws.plaintexts(model=RUN.model)[seg])
    sign, kk = r91.FORMS[form]
    c, j = [], off
    for t, r in enumerate(p):
        if r == lp.F:
            c.append(lp.F)
            continue
        c.append(int(sign * (r + kk * k[j] + named[wname][widx[t] + woff]) % lp.N))
        j += 1
    c, n = np.array(c), len(k) - len(c)
    pre = gs.scores(c=c[: r99.PRE], widx=widx[: r99.PRE], k=gs.key(k=k), form=form, offs=np.arange(n), excl=seg)
    return int((pre > pre[off]).sum()) + 1, max(r99.TOP, int(np.ceil(r99.TOP * n / 10_000)))


def main() -> None:
    """Plant controls in the artefact byte streams, search them and report coverage and ranks."""
    rng = np.random.default_rng(125)
    named, ks = r95.streams(), ws.text_streams(texts=RUN.texts)
    plan, wnames = [], list(named)
    for s in range(CONTROLS):
        seg = int(rng.choice(r100.CONTROL_SEGMENTS))
        n = sum(map(len, lp.plain_segments()[seg]))
        fit = [name for name in ks if len(ks[name]) > n + r99.TOP]
        kname = fit[rng.integers(len(fit))]
        off = int(rng.integers(len(ks[kname]) - n))
        form = RUN.forms[rng.integers(len(RUN.forms))]
        plan.append(
            (RUN, s, "text", seg, kname, off, form, int(rng.integers(1_000)), wnames[rng.integers(len(wnames))])
        )
    print(f"python {sys.version.split()[0]}; artefact streams {len(ks)}; controls {CONTROLS}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(ws._control, plan))
        ranks = list(pool.map(_rank, plan))
    passed = exact = 0
    for p, (sc, desc), (rank, top) in zip(plan, res, ranks, strict=True):
        hit = desc.endswith(f"{p[6]} offset {p[5]}")
        passed += sc > LINE
        exact += hit
        print(f"   {sc:.3f} {desc}; exact {hit}; prefilter rank {rank:,} of top {top:,}; margin {sc - LINE:.3f}")
    print(
        f"byte-stream power: {passed} of {CONTROLS} above #124's highest line {LINE}; exact offsets {exact}; "
        f"stands: {passed >= PASS}"
    )


if __name__ == "__main__":
    main()
