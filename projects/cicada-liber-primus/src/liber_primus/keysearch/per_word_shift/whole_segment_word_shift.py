"""Roadmap #100: #097's named streams, per-word shift and F interrupters, scored on each unsolved segment whole instead
of its 200-rune head, through #099's programme; the line and power gate are #097's, with controls on solved segments
2 and 3 whole.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.whole_segment_word_shift
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

CONTROL_SEGMENTS = (2, 3)


def whole(words: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Return a segment's runes and each rune's word index."""
    runes = [r for w in words for r in w]
    widx = [j for j, w in enumerate(words) for _ in w]
    return np.array(runes, dtype=np.int64), np.array(widx, dtype=np.int64)


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int) -> tuple[float, str]:
    """Return the best interrupter-maximised score over every allowed offset and form."""
    offs = np.arange(min(r95.OFFSETS, len(k) - len(c)))
    best = (-99.0, "")
    for form in r91.FORMS:
        sc = r99.programme(c=c, widx=widx, k=k, form=form, offs=offs, excl=excl)
        o = int(np.argmax(sc))
        if sc[o] > best[0]:
            best = (float(sc[o]), f"{form} offset {o}")
    return best


def _work(item: tuple[str, int, np.ndarray, np.ndarray, np.ndarray]) -> tuple:
    name, i, c, cn, widx = item
    k = r95.streams()[name]
    real, desc = search(c=c, widx=widx, k=k, excl=-1)
    null, _ = search(c=cn, widx=widx, k=k, excl=-1)
    return real, null, name, i, desc


def _control(item: tuple[int, int, str, int, str, int, str]) -> tuple[float, str]:
    seed, seg, kname, off, form, woff, wname = item
    ks = r95.streams()
    p, widx = whole(words=lp.plain_segments()[seg])
    sign, kk = r91.FORMS[form]
    c, j = [], off
    for t, r in enumerate(p):
        if r == lp.F:
            c.append(lp.F)
            continue
        c.append(int(sign * (r + kk * ks[kname][j] + ks[wname][widx[t] + woff]) % lp.N))
        j += 1
    sc, desc = search(c=np.array(c), widx=widx, k=ks[kname], excl=seg)
    return sc, f"control {seed}: segment {seg} whole ({len(p)} runes), {kname} {form} offset {off} → {desc}"


def main() -> None:
    """Plan controls, search the named streams on whole segments and copies and report the gate."""
    rng = np.random.default_rng(3301)
    segs, ks = lp.segments(), r95.streams()
    heads = []
    for i in lp.UNSOLVED:
        c, widx = whole(words=segs[i][0])
        if len(c) >= r91.HEAD:
            heads.append((i, c, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx))
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; segments {[(i, len(c)) for i, c, *_ in heads]}")
    names = list(ks)
    plan = []
    for s in range(r95.CONTROLS):
        seg, kname = int(rng.choice(CONTROL_SEGMENTS)), names[rng.integers(len(names))]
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
    with ProcessPoolExecutor(max_workers=12) as pool:
        ctrl = list(pool.map(_control, plan))
        rows = list(pool.map(_work, [(name, i, c, cn, widx) for name in ks for i, c, cn, widx in heads]))
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    seg_max = [max(r[1] for r in rows if r[3] == i) for i, *_ in heads]
    line = float(null.max() + np.std(seg_max))
    passed = sum(sc > line for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; above line {sc > line}, margin {sc - line:.3f}")
    print(f"power gate: {passed} of {r95.CONTROLS} controls above the line; the round is a test: {passed >= r95.GATE}")
    print(
        f"#100 whole segments: searches {len(rows)}; null max {null.max():.3f}, segment spread {np.std(seg_max):.3f}, "
        f"line {line:.3f}; real max {real.max():.3f}; real hits {int((real > line).sum())}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
