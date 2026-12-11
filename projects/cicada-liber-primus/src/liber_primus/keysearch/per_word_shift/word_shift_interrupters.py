"""Roadmap #097: #095's per-word shift plus named running key, with each ciphertext F either enciphered or an
interrupter (plaintext F, unshifted, no key consumed). A dynamic programme over words, keyed by the interrupters so
far, maximises the interrupter choice exactly; the line is the null maximum plus the spread of segment null maxima.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.word_shift_interrupters
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

OFFS = np.arange(r95.OFFSETS)


def word_ll(
    c: np.ndarray, *, pos: np.ndarray, inter: tuple[int, ...], before: int, k: np.ndarray, form: str, excl: int
):
    """Return each offset's log2-likelihood of one word, summed over its first rune, given its interrupters."""
    lu, lb, lt = r95.word_model(excl=excl)
    sign, ks = r91.FORMS[form]
    free = [t for t in pos if t not in inter]
    runes = np.full((len(OFFS), lp.N, len(pos)), lp.F, dtype=np.int64)
    if free:
        idx = np.array([t - before - sum(i < t for i in inter) for t in free])
        dc = np.diff(c[free]) % lp.N
        dk = k[idx[None, 1:] + OFFS[:, None]] - k[idx[None, :-1] + OFFS[:, None]]
        rel = np.concatenate([np.zeros((len(OFFS), 1), dtype=np.int64), np.cumsum(sign * dc - ks * dk, axis=1)], axis=1)
        cols = [int(np.flatnonzero(pos == t)[0]) for t in free]
        runes[:, :, cols] = (np.arange(lp.N)[None, :, None] + rel[:, None, :]) % lp.N
    ll = lu[runes[..., 0]]
    if len(pos) > 1:
        ll = ll + lb[runes[..., 0], runes[..., 1]]
    if len(pos) > 2:
        ll = ll + lt[runes[..., :-2], runes[..., 1:-1], runes[..., 2:]].sum(axis=2)
    if not free:
        return ll[:, 0]
    mx = ll.max(axis=1)
    return mx + np.log2(np.exp2(ll - mx[:, None]).sum(axis=1))


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int) -> tuple[float, str]:
    """Return the best interrupter-maximised score over every offset and form."""
    nf = int((c == lp.F).sum())
    ndiff = int(sum(len(np.flatnonzero(widx == j)) - 1 for j in np.unique(widx)))
    best = (-99.0, "")
    for form in r91.FORMS:
        dp = np.full((len(OFFS), nf + 1), -np.inf)
        dp[:, 0] = 0.0
        for j in np.unique(widx):
            pos = np.flatnonzero(widx == j)
            fs = [int(t) for t in pos if c[t] == lp.F]
            reach = int((c[: pos[0]] == lp.F).sum())
            new = np.full_like(dp, -np.inf)
            for s in range(reach + 1):
                if np.isneginf(dp[:, s]).all():
                    continue
                for r in range(len(fs) + 1):
                    for inter in combinations(fs, r):
                        ll = word_ll(c=c, pos=pos, inter=inter, before=s, k=k, form=form, excl=excl)
                        new[:, s + r] = np.maximum(new[:, s + r], dp[:, s] + ll)
            dp = new
        sc = dp.max(axis=1) / ndiff
        o = int(np.argmax(sc))
        if sc[o] > best[0]:
            best = (float(sc[o]), f"{form} offset {o}, interrupters {int(np.argmax(dp[o]))}")
    return best


def _work(item: tuple[str, list[tuple]]) -> list[tuple]:
    name, heads = item
    k = r95.streams()[name]
    rows = []
    for i, c, cn, widx in heads:
        real, desc = search(c=c, widx=widx, k=k, excl=-1)
        null, _ = search(c=cn, widx=widx, k=k, excl=-1)
        rows.append((real, null, name, i, desc))
    return rows


def _control(item: tuple[int, int, str, int, str, int, str]) -> tuple[float, str]:
    seed, seg, kname, off, form, woff, wname = item
    ks = r95.streams()
    p, widx = r91.head(words=lp.plain_segments()[seg])
    sign, kk = r91.FORMS[form]
    c, j = [], off
    for t, r in enumerate(p):
        if r == lp.F:
            c.append(lp.F)
            continue
        c.append(int(sign * (r + kk * ks[kname][j] + ks[wname][widx[t] + woff]) % lp.N))
        j += 1
    sc, desc = search(c=np.array(c), widx=widx, k=ks[kname], excl=seg)
    return sc, f"control {seed}: segment {seg + 1} ({int((p == lp.F).sum())} F), {kname} {form} offset {off} → {desc}"


def main() -> None:
    """Plan controls, search heads and permuted copies with F interrupters and report the gate."""
    rng = np.random.default_rng(3301)
    segs, ks = lp.segments(), r95.streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; offsets {len(OFFS)}; forms {len(r91.FORMS)}")
    heads = []
    for i in lp.UNSOLVED:
        c, widx = r91.head(words=segs[i][0])
        if len(c) == r91.HEAD:
            heads.append((i, c, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx))
    solved = [n for n, ws in enumerate(lp.plain_segments()) if sum(map(len, ws)) >= r91.HEAD]
    names = list(ks)
    plan = [
        (
            s,
            int(rng.choice(solved)),
            names[rng.integers(len(names))],
            int(rng.integers(r95.OFFSETS)),
            list(r91.FORMS)[rng.integers(3)],
            int(rng.integers(1_000)),
            names[rng.integers(len(names))],
        )
        for s in range(r95.CONTROLS)
    ]
    with ProcessPoolExecutor(max_workers=12) as pool:
        ctrl = list(pool.map(_control, plan))
        rows = [r for rs in pool.map(_work, [(name, heads) for name in ks]) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    seg_max = [max(r[1] for r in rows if r[3] == i) for i, *_ in heads]
    line = float(null.max() + np.std(seg_max))
    passed = sum(sc > line for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; above line {sc > line}")
    print(f"power gate: {passed} of {r95.CONTROLS} controls above the line; the round is a test: {passed >= r95.GATE}")
    print(
        f"#097 interrupters: searches {len(rows)}; null max {null.max():.3f}, segment spread {np.std(seg_max):.3f}, "
        f"line {line:.3f}; real max {real.max():.3f}; real hits {int((real > line).sum())}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
