"""Roadmap #099: #096's text streams under any per-word shift with #097's F interrupters. A word's score with s
interrupters before it at offset o equals its score with none at o - s, so each word and interrupter subset is
scored once per offset. 60-rune programme at every offset, top 8 on the full head; #097's line and power gate.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.text_streams_interrupters
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

PRE, TOP, CHUNK = 60, 8, 16_384
# interrupter-free words up to this length are scored from a table of their difference patterns (29^4 rows at most)
TABLED, TABLE_CHUNK = 5, 20_000


@cache
def _flat(excl: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lu, lb, lt = r95.word_model(excl=excl)
    return lu, lb.ravel(), lt.ravel()


def _marginal(runes: np.ndarray, *, excl: int) -> np.ndarray:
    lu, lb, lt = _flat(excl=excl)
    ll = lu[runes[..., 0]]
    if runes.shape[-1] > 1:
        ll = ll + lb[runes[..., 0] * lp.N + runes[..., 1]]
    if runes.shape[-1] > 2:
        ll = ll + lt[(runes[..., :-2] * lp.N + runes[..., 1:-1]) * lp.N + runes[..., 2:]].sum(axis=-1)
    mx = ll.max(axis=1)
    return mx + np.log2(np.exp2(ll - mx[:, None]).sum(axis=1))


@cache
def table(excl: int, length: int) -> np.ndarray:
    """Return the first-rune-summed log2-likelihood of every within-word difference pattern of one word length."""
    codes = np.arange(lp.N ** (length - 1))
    out = np.empty(len(codes))
    for a in range(0, len(codes), TABLE_CHUNK):
        part = codes[a : a + TABLE_CHUNK]
        d = (part[:, None] // lp.N ** np.arange(length - 1)[None, :]) % lp.N
        rel = np.concatenate([np.zeros((len(part), 1), dtype=np.int64), np.cumsum(d, axis=1)], axis=1)
        out[a : a + len(part)] = _marginal(runes=(np.arange(lp.N)[None, :, None] + rel[:, None, :]) % lp.N, excl=excl)
    return out


def word_ll(
    c: np.ndarray, *, pos: np.ndarray, inter: tuple[int, ...], k: np.ndarray, form: str, offs: np.ndarray, excl: int
):
    """Return each offset's log2-likelihood of one word with no interrupters before it, summed over its first rune."""
    sign, ks = r91.FORMS[form]
    if not inter and 2 <= len(pos) <= TABLED:
        dk = k[pos[None, 1:] + offs[:, None]] - k[pos[None, :-1] + offs[:, None]]
        d = (sign * np.diff(c[pos])[None, :] - ks * dk) % lp.N
        return table(excl=excl, length=len(pos))[d @ lp.N ** np.arange(len(pos) - 1)]
    free = [t for t in pos if t not in inter]
    runes = np.full((len(offs), lp.N, len(pos)), lp.F, dtype=np.int32)
    if free:
        idx = np.array([t - sum(i < t for i in inter) for t in free])
        dc = np.diff(c[free]) % lp.N
        dk = k[idx[None, 1:] + offs[:, None]] - k[idx[None, :-1] + offs[:, None]]
        rel = np.concatenate([np.zeros((len(offs), 1), dtype=np.int64), np.cumsum(sign * dc - ks * dk, axis=1)], axis=1)
        cols = [int(np.flatnonzero(pos == t)[0]) for t in free]
        runes[:, :, cols] = (np.arange(lp.N)[None, :, None] + rel[:, None, :]) % lp.N
    return _marginal(runes=runes if free else runes[:, :1], excl=excl)


def programme(c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str, offs: np.ndarray, excl: int) -> np.ndarray:
    """Return each offset's interrupter-maximised score per within-word difference."""
    nf = int((c == lp.F).sum())
    ext = np.arange(offs[0] - nf, offs[-1] + 1)
    valid = ext >= 0
    dp = np.full((len(offs), nf + 1), -np.inf)
    dp[:, 0] = 0.0
    ndiff = 0
    for j in np.unique(widx):
        pos = np.flatnonzero(widx == j)
        ndiff += len(pos) - 1
        fs = [int(t) for t in pos if c[t] == lp.F]
        reach = int((c[: pos[0]] == lp.F).sum())
        new = np.full_like(dp, -np.inf)
        for r in range(len(fs) + 1):
            for inter in combinations(fs, r):
                ll0 = np.full(len(ext), -np.inf)
                ll0[valid] = word_ll(c=c, pos=pos, inter=inter, k=k, form=form, offs=ext[valid], excl=excl)
                for s in range(reach + 1):
                    shifted = ll0[nf - s : nf - s + len(offs)]
                    new[:, s + r] = np.maximum(new[:, s + r], dp[:, s] + shifted)
        dp = new
    return dp.max(axis=1) / ndiff


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int) -> tuple[float, str]:
    """Return the best full-head score over the 60-rune programme's top offsets and every form."""
    n = len(k) - len(c)
    best = (-99.0, "")
    for form in r91.FORMS:
        pre = np.empty(n)
        for a in range(0, n, CHUNK):
            offs = np.arange(a, min(a + CHUNK, n))
            pre[a : a + len(offs)] = programme(c=c[:PRE], widx=widx[:PRE], k=k, form=form, offs=offs, excl=excl)
        for o in np.argsort(-pre)[:TOP]:
            sc = float(programme(c=c, widx=widx, k=k, form=form, offs=np.array([o]), excl=excl)[0])
            if sc > best[0]:
                best = (sc, f"{form} offset {int(o)}")
    return best


def _work(item: tuple[str, list[tuple]]) -> list[tuple]:
    name, heads = item
    k = r96.streams()[name]
    rows = []
    for i, c, cn, widx in heads:
        real, desc = search(c=c, widx=widx, k=k, excl=-1)
        null, _ = search(c=cn, widx=widx, k=k, excl=-1)
        rows.append((real, null, name, i, desc))
    return rows


def _control(item: tuple[int, int, str, int, str, int, str]) -> tuple[float, str]:
    seed, seg, kname, off, form, woff, wname = item
    k, named = r96.streams()[kname], r95.streams()
    p, widx = r91.head(words=lp.plain_segments()[seg])
    sign, kk = r91.FORMS[form]
    c, j = [], off
    for t, r in enumerate(p):
        if r == lp.F:
            c.append(lp.F)
            continue
        c.append(int(sign * (r + kk * k[j] + named[wname][widx[t] + woff]) % lp.N))
        j += 1
    sc, desc = search(c=np.array(c), widx=widx, k=k, excl=seg)
    return sc, f"control {seed}: segment {seg + 1}, {kname} {form} offset {off} → {desc}"


def main() -> None:
    """Plan controls, run the interrupter search on the heads and permuted copies and report the gate."""
    rng = np.random.default_rng(3301)
    segs, ks = lp.segments(), r96.streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; offsets {sum(len(k) for k in ks.values())}", flush=True)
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
    seg_max = [max(r[1] for r in rows if r[3] == i) for i, *_ in heads]
    line = float(null.max() + np.std(seg_max))
    passed = sum(sc > line for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; above line {sc > line}")
    print(f"power gate: {passed} of {r95.CONTROLS} controls above the line; the round is a test: {passed >= r95.GATE}")
    print(
        f"#099 texts with interrupters: searches {len(rows)}; null max {null.max():.3f}, segment spread "
        f"{np.std(seg_max):.3f}, line {line:.3f}; real max {real.max():.3f}; real hits {int((real > line).sum())}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
