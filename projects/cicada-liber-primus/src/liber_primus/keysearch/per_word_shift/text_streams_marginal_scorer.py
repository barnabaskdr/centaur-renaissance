"""Roadmap #096: #095's marginal within-word scorer on #086's 182 text streams at every offset. A 60-rune prefilter
keeps the top 8 offsets per stream, form and segment for the full 200-rune head; the hit line is the null searches'
maximum, and a 20-control power gate run with the prefilter decides whether the round is a test.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.text_streams_marginal_scorer
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.per_word_shift import word_shift_text_streams as r92
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

PRE, TOP, CHUNK = 60, 8, 32_768


@cache
def streams() -> dict[str, np.ndarray]:
    """Return the text streams longer than a head."""
    return {name: k for name, k in r92.streams().items() if len(k) > r91.HEAD}


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int) -> tuple[float, str]:
    """Return the best full-head score over the prefilter's top offsets and every form."""
    n = len(k) - len(c)
    dc = np.diff(c) % lp.N
    best = (-99.0, "")
    for form, (sign, ks) in r91.FORMS.items():
        pre = np.empty(n)
        t = np.arange(1, PRE)
        for a in range(0, n, CHUNK):
            offs = np.arange(a, min(a + CHUNK, n))
            dk = k[t[None, :] + offs[:, None]] - k[t[None, :] - 1 + offs[:, None]]
            dp = np.concatenate(
                [np.zeros((len(offs), 1), dtype=np.int64), (sign * dc[None, : PRE - 1] - ks * dk) % lp.N], axis=1
            )
            pre[a : a + len(offs)] = r95.score(dp=dp, widx=widx[:PRE], excl=excl)
        top, t = np.argsort(-pre)[:TOP], np.arange(1, len(c))
        dk = k[t[None, :] + top[:, None]] - k[t[None, :] - 1 + top[:, None]]
        dp = np.concatenate([np.zeros((TOP, 1), dtype=np.int64), (sign * dc[None, :] - ks * dk) % lp.N], axis=1)
        sc = r95.score(dp=dp, widx=widx, excl=excl)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), f"{form} offset {int(top[j])}")
    return best


def _work(item: tuple[str, list[tuple]]) -> list[tuple]:
    name, heads = item
    k = streams()[name]
    rows = []
    for i, c, cn, widx in heads:
        real, desc = search(c=c, widx=widx, k=k, excl=-1)
        null, _ = search(c=cn, widx=widx, k=k, excl=-1)
        rows.append((real, null, name, i, desc))
    return rows


def _control(item: tuple[int, int, str, int, str, int, str]) -> tuple[float, str]:
    seed, seg, kname, off, form, woff, wname = item
    k, named = streams()[kname], r95.streams()
    p, widx = r91.head(words=lp.plain_segments()[seg])
    sign, kk = r91.FORMS[form]
    c = (sign * (p + kk * k[np.arange(len(p)) + off] + named[wname][widx + woff])) % lp.N
    sc, desc = search(c=c, widx=widx, k=k, excl=seg)
    return sc, f"control {seed}: segment {seg + 1}, {kname} {form} offset {off}, per-word {wname} {woff} → {desc}"


def main() -> None:
    """Plan controls, run the prefiltered marginal search on heads and copies and report the gate."""
    rng = np.random.default_rng(3301)
    segs, ks = lp.segments(), streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; offsets {sum(len(k) for k in ks.values())}")
    heads = []
    for i in lp.UNSOLVED:
        c, widx = r91.head(words=segs[i][0])
        if len(c) == r91.HEAD:
            heads.append((i, c, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx))
    solved = [n for n, ws in enumerate(lp.plain_segments()) if sum(map(len, ws)) >= r91.HEAD]
    names, wnames = list(ks), list(r95.streams())
    plan = []
    for s in range(r95.CONTROLS):
        kname = names[rng.integers(len(names))]
        plan.append(
            (
                s,
                int(rng.choice(solved)),
                kname,
                int(rng.integers(len(ks[kname]) - r91.HEAD)),
                list(r91.FORMS)[rng.integers(3)],
                int(rng.integers(1_000)),
                wnames[rng.integers(len(wnames))],
            )
        )
    with ProcessPoolExecutor(max_workers=12) as pool:
        ctrl = list(pool.map(_control, plan))
        rows = [r for rs in pool.map(_work, [(name, heads) for name in ks]) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    line = float(null.max())
    passed = sum(sc > line for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; above line {sc > line}")
    print(f"power gate: {passed} of {r95.CONTROLS} controls above the line; the round is a test: {passed >= r95.GATE}")
    print(
        f"#096 text streams, within-word marginal: searches {len(rows)}; line (null max) {line:.3f}; "
        f"real max {real.max():.3f}; real hits {int((real > line).sum())}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
