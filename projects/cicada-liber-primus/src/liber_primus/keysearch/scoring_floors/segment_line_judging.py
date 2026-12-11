"""Roadmap #101: #100's whole-segment search judged against a line per segment, a Gumbel fit to 10 difference-permuted
copies' maxima over the streams at an overall 1% false-alarm rate over 8 segments; copy 0 and the controls are
#100's own.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.segment_line_judging
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

COPIES, ALPHA = 10, 0.01


def _work(item: tuple[str, int, int, np.ndarray, np.ndarray]) -> tuple[str, int, int, float, str]:
    name, i, copy, c, widx = item
    sc, desc = r100.search(c=c, widx=widx, k=r95.streams()[name], excl=-1)
    return name, i, copy, sc, desc


def gumbel_line(maxima: np.ndarray, *, q: float) -> float:
    """Return a moment-fitted Gumbel quantile of the maxima, or their largest value if that is higher."""
    beta = float(np.std(maxima)) * np.sqrt(6) / np.pi
    mu = float(np.mean(maxima)) - 0.5772 * beta
    return max(mu - beta * np.log(-np.log(q)), float(maxima.max()))


def main() -> None:
    """Search the permuted copies and controls, fit each segment's line and judge the real maxima."""
    rng, more = np.random.default_rng(3301), np.random.default_rng(3302)
    segs, ks = lp.segments(), r95.streams()
    texts = []
    for i in lp.UNSOLVED:
        c, widx = r100.whole(words=segs[i][0])
        if len(c) >= r91.HEAD:
            texts.append((i, c, widx, [np.array(dshuffle(c=c, rng=rng), dtype=np.int64)]))
    for _, c, _, copies in texts:
        copies += [np.array(dshuffle(c=c, rng=more), dtype=np.int64) for _ in range(COPIES - 1)]
    names = list(ks)
    plan = []
    for s in range(r95.CONTROLS):
        seg, kname = int(rng.choice(r100.CONTROL_SEGMENTS)), names[rng.integers(len(names))]
        n = sum(map(len, lp.plain_segments()[seg]))
        plan.append(
            (
                s,
                seg,
                kname,
                int(rng.integers(min(r95.OFFSETS, len(ks[kname]) - n))),
                list(r91.FORMS)[rng.integers(3)],
                int(rng.integers(1_000)),
                names[rng.integers(len(names))],
            )
        )
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; segments {[(i, len(c)) for i, c, *_ in texts]}")
    items = [(n, i, -1, c, w) for n in ks for i, c, w, _ in texts]
    items += [(n, i, j, cn, w) for n in ks for i, _, w, cs in texts for j, cn in enumerate(cs)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        ctrl = list(pool.map(r100._control, plan))
        rows = list(pool.map(_work, items))
    q = 1 - ALPHA / len(texts)
    lines, hits = {}, 0
    for i, *_ in texts:
        maxima = np.array([max(r[3] for r in rows if r[1] == i and r[2] == j) for j in range(COPIES)])
        lines[i] = gumbel_line(maxima=maxima, q=q)
        best = max((r for r in rows if r[1] == i and r[2] == -1), key=lambda r: r[3])
        hit = best[3] > lines[i]
        hits += hit
        print(
            f"   segment {i}: copy maxima {maxima.min():.3f} to {maxima.max():.3f}, line {lines[i]:.3f}; "
            f"real max {best[3]:.3f} ({best[0]} {best[4]}); hit {hit}"
        )
    top = max(lines.values())
    passed = sum(sc > top for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; margin over the highest line {sc - top:.3f}")
    print(
        f"power gate: {passed} of {r95.CONTROLS} controls above the highest line {top:.3f}; test: {passed >= r95.GATE}"
    )
    print(f"#101 lines per segment: searches {len(rows)}; real hits {hits} of {len(texts)} segments")


if __name__ == "__main__":
    main()
