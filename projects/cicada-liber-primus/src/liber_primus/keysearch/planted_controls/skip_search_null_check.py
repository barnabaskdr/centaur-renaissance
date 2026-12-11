"""Roadmap #130: the skip-aware rescorer checked against #114 with skips off, its null rise over 20 permuted copies,
and its power on #129's 40 controls, plain and skipping, against #119's highest line plus that rise.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.skip_search_null_check
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.planted_controls import skip_control_power as r129
from liber_primus.keysearch.shared_engines import compiled_prefilter as r114
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

RUN, LINE, PASS, NULLS = r129.RUN, r129.LINE, r129.PASS, 20


def _equal(item: tuple) -> float:
    ws.use(model=RUN.model)
    c, widx, _ = r129.encipher(item=item, skip=False)
    k = np.asarray(ws.streams(family=item[1], texts=RUN.texts)[item[3]], dtype=np.int64)
    gap = 0.0
    for form in RUN.forms:
        offs = sk.candidates(family=item[1], c=c, widx=widx, k=k, form=form, excl=item[2], scale=1, windows=1)
        a = sk.programme_at(c=c, widx=widx, k=k, form=form, offs=offs, excl=item[2], slack=0, skips=False)
        b = r114.programme_at(c=c, widx=widx, k=k, form=form, offs=offs, excl=item[2])
        gap = max(gap, float(np.abs(a - b).max()))
    return gap


def _null(job: tuple) -> tuple[float, float, str]:
    seed, i, family, kname = job
    ws.use(model=RUN.model)
    c, widx = r100.whole(words=lp.segments()[i][0])
    c = np.array(ws.dshuffle(c=c, rng=np.random.default_rng(seed)), dtype=np.int64)
    k = np.asarray(ws.streams(family=family, texts=RUN.texts)[kname], dtype=np.int64)
    plain, _ = ws.search_gpu(family=family, c=c, widx=widx, k=k, excl=-1, forms=RUN.forms, scale=1)
    skip, desc = sk.search_skip(family=family, c=c, widx=widx, k=k, excl=-1, forms=RUN.forms, scale=1, windows=1)
    return plain, skip, f"segment {i} copy, {family} {kname} {desc}"


def _power(job: tuple[tuple, bool]) -> tuple[float, str]:
    item, skip = job
    ws.use(model=RUN.model)
    c, widx, _ = r129.encipher(item=item, skip=skip)
    k = np.asarray(ws.streams(family=item[1], texts=RUN.texts)[item[3]], dtype=np.int64)
    return sk.search_skip(family=item[1], c=c, widx=widx, k=k, excl=item[2], forms=RUN.forms, scale=1, windows=1)


def main() -> None:
    """Check the rescorer, measure its null rise on permuted copies and report power on the controls."""
    items = r129.plan(seed=129, count=r129.CONTROLS)
    rng = np.random.default_rng(130)
    segs = [i for i in lp.UNSOLVED if len(lp.segments()[i][0]) and sum(map(len, lp.segments()[i][0])) >= r91.HEAD]
    nulls = []
    for s in range(NULLS):
        family = ("named", "text")[s % 2]
        i = int(rng.choice(segs))
        n = sum(map(len, lp.segments()[i][0]))
        ks = ws.streams(family=family, texts=RUN.texts)
        fit = [name for name in ks if len(ks[name]) > n + sk.CANDIDATES]
        nulls.append((1300 + s, i, family, fit[rng.integers(len(fit))]))
    print(f"python {sys.version.split()[0]}; controls {len(items)}; nulls {NULLS}; slack {sk.SLACK}", flush=True)
    jobs = [(item, skip) for skip in (False, True) for item in items]
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        gaps = list(pool.map(_equal, items))
        print(f"equivalence with skips off: largest gap {max(gaps):.2e}; equal: {max(gaps) < 1e-9}", flush=True)
        null = list(pool.map(_null, nulls))
        res = dict(zip(jobs, pool.map(_power, jobs), strict=True))
    for plain, skip, desc in null:
        print(f"   null {desc}: plain {plain:.3f}, skip {skip:.3f}, rise {skip - plain:.3f}")
    delta = max(skip - plain for plain, skip, _ in null)
    line = LINE + delta
    print(
        f"null rise Δ {delta:.3f}; line {line:.3f}; null maxima plain {max(n[0] for n in null):.3f}, "
        f"skip {max(n[1] for n in null):.3f}",
        flush=True,
    )
    passed = {}
    for skip in (False, True):
        passed[skip] = exact = 0
        for item in items:
            sc, desc = res[(item, skip)]
            hit = desc.endswith(f"{item[5]} offset {item[4]}")
            passed[skip] += sc > line
            exact += hit
            print(
                f"   {'skip' if skip else 'plain'} control {item[0]}: segment {item[2]}, {item[1]} {item[3]} {item[5]} "
                f"offset {item[4]} → {sc:.3f} ({desc}); exact {hit}; margin {sc - line:.3f}"
            )
        print(f"{'skip' if skip else 'plain'}: {passed[skip]} of {len(items)} above {line:.3f}; exact {exact}")
    print(f"skip search has power: {passed[True] >= PASS and passed[False] >= PASS}")


if __name__ == "__main__":
    main()
