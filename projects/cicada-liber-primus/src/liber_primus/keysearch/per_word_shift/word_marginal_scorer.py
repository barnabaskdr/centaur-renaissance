"""Roadmap #095: running keys under any per-word shift, scored on within-word differences by each word's likelihood
summed over its 29 possible first runes, so the shift needs no choice. Named streams at every offset below 14,000;
the hit line is the null searches' maximum; a 20-control power gate decides whether the round is a test.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.word_marginal_scorer
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

OFFSETS, CONTROLS, GATE = 14_000, 20, 18


@cache
def word_model(excl: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return log2 unigram, bigram and interpolated trigram tables of the solved words, without segment excl."""
    u, b, t = np.full(lp.N, 0.1), np.full((lp.N, lp.N), 0.1), np.full((lp.N, lp.N, lp.N), 0.1)
    for n, ws in enumerate(lp.plain_segments()):
        if n == excl:
            continue
        for w in ws:
            for i, c in enumerate(w):
                u[c] += 1
                if i:
                    b[w[i - 1], c] += 1
                if i > 1:
                    t[w[i - 2], w[i - 1], c] += 1
    u, b, t = u / u.sum(), b / b.sum(axis=1, keepdims=True), t / t.sum(axis=2, keepdims=True)
    return np.log2(u), np.log2(0.7 * b + 0.3 * u), np.log2(0.6 * t + 0.3 * b[None] + 0.1 * u)


def score(dp: np.ndarray, widx: np.ndarray, excl: int) -> np.ndarray:
    """Return each row's mean log2-likelihood per within-word difference, summed over every word's first rune."""
    lu, lb, lt = word_model(excl=excl)
    tot, n = np.zeros(dp.shape[0]), 0
    f = np.arange(lp.N)[None, :, None]
    for j in np.unique(widx):
        pos = np.flatnonzero(widx == j)
        if len(pos) < 2:
            continue
        rel = np.concatenate([np.zeros((dp.shape[0], 1), dtype=np.int64), np.cumsum(dp[:, pos[1:]], axis=1)], axis=1)
        c = (f + rel[:, None, :]) % lp.N
        ll = lu[c[..., 0]] + lb[c[..., 0], c[..., 1]]
        if c.shape[2] > 2:
            ll = ll + lt[c[..., :-2], c[..., 1:-1], c[..., 2:]].sum(axis=2)
        mx = ll.max(axis=1)
        tot += mx + np.log2(np.exp2(ll - mx[:, None]).sum(axis=1))
        n += len(pos) - 1
    return tot / n


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int) -> tuple[float, str]:
    """Return the best score over every offset and form, with the decoded differences' description."""
    t, offs = np.arange(1, len(c)), np.arange(OFFSETS)
    dc = np.diff(c) % lp.N
    dk = k[t[None, :] + offs[:, None]] - k[t[None, :] - 1 + offs[:, None]]
    best = (-99.0, "")
    for form, (sign, ks) in r91.FORMS.items():
        dp = np.concatenate([np.zeros((OFFSETS, 1), dtype=np.int64), (sign * dc[None, :] - ks * dk) % lp.N], axis=1)
        sc = score(dp=dp, widx=widx, excl=excl)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), f"{form} offset {j}")
    return best


def _work(item: tuple[str, np.ndarray, list[tuple]]) -> list[tuple]:
    name, k, heads = item
    rows = []
    for i, c, cn, widx in heads:
        real, desc = search(c=c, widx=widx, k=k, excl=-1)
        null, _ = search(c=cn, widx=widx, k=k, excl=-1)
        rows.append((real, null, name, i, desc))
    return rows


def _control(item: tuple[int, int, str, int, str, int, str]) -> tuple[float, str]:
    seed, seg, kname, off, form, woff, wname = item
    ks = streams()
    p, widx = r91.head(words=lp.plain_segments()[seg])
    sign, kk = r91.FORMS[form]
    # c from plaintext = sign * c - kk * key, plus the per-word shift
    c = (sign * (p + kk * ks[kname][np.arange(len(p)) + off] + ks[wname][widx + woff])) % lp.N
    sc, desc = search(c=c, widx=widx, k=ks[kname], excl=seg)
    return sc, f"control {seed}: segment {seg + 1}, {kname} {form} offset {off}, per-word {wname} {woff} → {desc}"


@cache
def streams() -> dict[str, np.ndarray]:
    """Return the named key families as int64 arrays reduced mod 29."""
    return {name: np.array(s, dtype=np.int64) % lp.N for name, s in keydiff.families().items()}


def main() -> None:
    """Plan controls, search heads and permuted copies with the marginal scorer and report the gate."""
    rng = np.random.default_rng(3301)
    segs, ks = lp.segments(), streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; offsets {OFFSETS}; forms {len(r91.FORMS)}")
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
            int(rng.integers(OFFSETS)),
            list(r91.FORMS)[rng.integers(3)],
            int(rng.integers(1_000)),
            names[rng.integers(len(names))],
        )
        for s in range(CONTROLS)
    ]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, [(name, k, heads) for name, k in ks.items()]) for r in rs]
        ctrl = list(pool.map(_control, plan))
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    line = float(null.max())
    passed = sum(sc > line for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; above line {sc > line}")
    print(f"power gate: {passed} of {CONTROLS} controls above the line; the round is a test: {passed >= GATE}")
    print(
        f"#095 within-word marginal: searches {len(rows)}; line (null max) {line:.3f}; real max {real.max():.3f}; "
        f"real hits {int((real > line).sum())}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
