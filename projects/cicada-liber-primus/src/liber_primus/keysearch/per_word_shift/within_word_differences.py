"""Roadmap #094: running keys under any per-word shift, searched on within-word differences, where the shift cancels. A
within-word difference prefilter keeps the top offsets; each word's first rune is then chosen of 29 by trigram fit,
left to right. Named streams and #086's text streams; a hit line calibrated on held-out segment 4; one control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.within_word_differences
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import word_shift_text_streams as r92
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

PRE, TOP, CHUNK, COPIES = 60, 8, 65_536, 20
NAMED = 14_000
HELD = 3


@cache
def _model(excl: int) -> lp.NGram:
    return lp.NGram([[r for w in ws for r in w] for n, ws in enumerate(lp.plain_segments()) if n != excl])


@cache
def _logq(excl: int) -> np.ndarray:
    d = [
        (w[t] - w[t - 1]) % lp.N
        for n, ws in enumerate(lp.plain_segments())
        if n != excl
        for w in ws
        for t in range(1, len(w))
    ]
    q = np.bincount(d, minlength=lp.N) + 0.5
    return np.log2(q / q.sum())


def inword(widx: np.ndarray) -> np.ndarray:
    """Return a mask marking each rune that continues the previous rune's word."""
    return np.r_[False, widx[1:] == widx[:-1]]


def decode(dp: np.ndarray, *, widx: np.ndarray, model: lp.NGram) -> np.ndarray:
    """Return (rows, runes) plaintexts from within-word differences, each word's first rune chosen by trigram fit."""
    rows, n = dp.shape
    out = np.zeros((rows, n), dtype=np.int64)
    f = np.arange(lp.N)[None, :, None]
    for j in np.unique(widx):
        pos = np.flatnonzero(widx == j)
        a, b = int(pos[0]), int(pos[-1]) + 1
        rel = np.concatenate([np.zeros((rows, 1), dtype=np.int64), np.cumsum(dp[:, a + 1 : b], axis=1)], axis=1)
        cand = (f + rel[:, None, :]) % lp.N
        ctx = np.broadcast_to(out[:, None, max(0, a - 2) : a], (rows, lp.N, min(a, 2)))
        seq = np.concatenate([ctx, cand], axis=2)
        # candidate runes with fewer than two runes before them score by unigram; the rest are all trigram terms
        sc = model.lu[cand[..., : max(0, 2 - a)]].sum(axis=2)
        if seq.shape[2] > 2:
            sc += model.lt[seq[..., :-2], seq[..., 1:-1], seq[..., 2:]].sum(axis=2)
        out[:, a:b] = cand[np.arange(rows), np.argmax(sc, axis=1)]
    return out


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, n: int, excl: int) -> tuple[float, str]:
    """Return the best decoded-head score over the prefilter's top offsets below n and every form."""
    model, logq, iw = _model(excl=excl), _logq(excl=excl), inword(widx=widx)
    dc = np.r_[0, np.diff(c)] % lp.N
    pre = np.flatnonzero(iw[:PRE])
    t = np.arange(len(c))
    best = (-99.0, "")
    for form, (sign, ks) in r91.FORMS.items():
        scores = np.empty(n)
        for a in range(0, n, CHUNK):
            offs = np.arange(a, min(a + CHUNK, n))
            dk = k[pre[None, :] + offs[:, None]] - k[pre[None, :] - 1 + offs[:, None]]
            scores[a : a + len(offs)] = logq[(sign * dc[pre][None, :] - ks * dk) % lp.N].mean(axis=1)
        top = np.argsort(-scores)[:TOP]
        dk = k[t[None, 1:] + top[:, None]] - k[t[None, 1:] - 1 + top[:, None]]
        dp = np.concatenate([np.zeros((TOP, 1), dtype=np.int64), (sign * dc[None, 1:] - ks * dk) % lp.N], axis=1)
        p = decode(dp=dp * iw[None, :], widx=widx, model=model)
        full = model.score_batch(p)
        j = int(np.argmax(full))
        if full[j] > best[0]:
            best = (float(full[j]), f"{form} offset {int(top[j])} :: {lp.latin(list(p[j][:30]))}")
    return best


def calibrate(rng: np.random.Generator) -> float:
    """Score held-out segment 4 against its permuted copies and return the midpoint hit line."""
    p, widx = r91.head(words=lp.plain_segments()[HELD])
    model, iw = _model(excl=HELD), inword(widx=widx)
    true = model.score(p)
    copies = []
    for _ in range(COPIES):
        s = np.array(dshuffle(c=p, rng=rng), dtype=np.int64)
        dp = (np.r_[0, np.diff(s)] % lp.N) * iw
        copies.append(float(model.score_batch(decode(dp=dp[None, :], widx=widx, model=model))[0]))
    line = (true + max(copies)) / 2
    print(
        f"calibration: true {true:.3f}; best-of-29 copies max {max(copies):.3f}, mean {np.mean(copies):.3f}; "
        f"line {line:.3f}; separates {max(copies) < true}"
    )
    return line


def control(line: float, ks: dict[str, np.ndarray]) -> None:
    """Plant a per-word Fibonacci plus phi(primes) control and report whether it clears the line."""
    p, widx = r91.head(words=lp.plain_segments()[HELD])
    k = ks["phi(primes)"]
    c = (p + ks["Fibonacci"][widx + 777] + k[np.arange(len(p)) + 1234]) % lp.N
    sc, desc = search(c=c, widx=widx, k=k, n=NAMED, excl=HELD)
    print(f"control per-word Fibonacci 777 + phi(primes) 1234: {sc:.3f} ({desc[:50]}); hit {sc >= line}", flush=True)


def _work(item: tuple[str, np.ndarray, int, list[tuple]]) -> list[tuple]:
    name, k, n, heads = item
    rows = []
    for i, c, cn, widx in heads:
        real, desc = search(c=c, widx=widx, k=k, n=n, excl=-1)
        null, _ = search(c=cn, widx=widx, k=k, n=n, excl=-1)
        rows.append((real, null, name, i, desc))
    return rows


def main() -> None:
    """Calibrate the line, run the control, then search named and text streams on the heads."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    named = {name: np.array(s, dtype=np.int64) % lp.N for name, s in keydiff.families().items()}
    texts = r92.streams()
    print(f"python {sys.version.split()[0]}; named {len(named)}; text streams {len(texts)}")
    line = calibrate(rng=rng)
    control(line=line, ks=named)
    heads = []
    for i in lp.UNSOLVED:
        c, widx = r91.head(words=segs[i][0])
        if len(c) == r91.HEAD:
            heads.append((i, c, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx))
    items = [(name, k, NAMED, heads) for name, k in named.items()]
    items += [(name, k, len(k) - r91.HEAD, heads) for name, k in texts.items() if len(k) > r91.HEAD]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, items) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"#094 within-word differences: searches {len(rows)}; line {line:.3f}; real max {real.max():.3f}, "
        f"null max {null.max():.3f}; real hits {int((real >= line).sum())}, null hits {int((null >= line).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
