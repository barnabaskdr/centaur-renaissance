"""Roadmap #114: #099's prefilter programme and #104's whole-segment programme compiled with numba, same model, tables,
interrupter states and per-word shift. Each (word, interrupter subset) is an item scored per key offset, then the
state DP runs.
"""

from functools import cache
from itertools import combinations

import numpy as np
from numba import njit

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99

NEG = -np.inf


def items(c: np.ndarray, widx: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return the flat item arrays of a text: per item its word, interrupter count, column span and tabled flag."""
    word, r, start, length, tab, reach, cols_c, cols_k = [], [], [], [], [], [], [], []
    for j, w in enumerate(np.unique(widx)):
        pos = np.flatnonzero(widx == w)
        fs = [int(t) for t in pos if c[t] == lp.F]
        before = int((c[: pos[0]] == lp.F).sum())
        reach.append(before)
        for n in range(len(fs) + 1):
            for inter in combinations(fs, n):
                word.append(j)
                r.append(n)
                start.append(len(cols_c))
                length.append(len(pos))
                tab.append(not inter and 2 <= len(pos) <= r99.TABLED)
                for t in pos:
                    cols_c.append(int(c[t]))
                    # the key index of a free rune drops by the interrupters before it in its word; -1 marks one
                    cols_k.append(-1 if t in inter else int(t) - sum(i < t for i in inter))
    return tuple(np.array(a, dtype=np.int64) for a in (word, r, start, length, tab, reach, cols_c, cols_k))


@njit(cache=False)
def _word_ll(it, e, k, sign, ks, r_start, r_len, r_tab, cols_c, cols_k, tables, base, lu, lb, lt, rel):
    a, n = r_start[it], r_len[it]
    if r_tab[it]:
        code, mult = 0, 1
        for i in range(n - 1):
            d = (
                sign * (cols_c[a + i + 1] - cols_c[a + i]) - ks * (k[cols_k[a + i + 1] + e] - k[cols_k[a + i] + e])
            ) % 29
            code += d * mult
            mult *= 29
        return tables[base[n] + code]
    prev, acc, free = -1, 0, 0
    for i in range(n):
        q = cols_k[a + i]
        if q < 0:
            rel[i] = -1
            continue
        if prev >= 0:
            acc += sign * ((cols_c[a + i] - cols_c[a + prev]) % 29) - ks * (k[q + e] - k[cols_k[a + prev] + e])
        rel[i] = acc % 29
        prev = i
        free += 1
    tot = 0.0
    # linear-space probabilities: words stay far above float64's underflow, and no exp2 runs per first rune
    for f in range(29 if free else 1):
        x0 = 0 if rel[0] < 0 else (f + rel[0]) % 29
        pr = lu[x0]
        if n > 1:
            x1 = 0 if rel[1] < 0 else (f + rel[1]) % 29
            pr *= lb[x0 * 29 + x1]
            p2, p1 = x0, x1
            for i in range(2, n):
                x = 0 if rel[i] < 0 else (f + rel[i]) % 29
                pr *= lt[(p2 * 29 + p1) * 29 + x]
                p2, p1 = p1, x
        tot += pr
    return np.log2(tot)


@njit(cache=False)
def _chunk(lo, hi, nf, k, sign, ks, word, r, start, length, tab, reach, cols_c, cols_k, tables, base, lu, lb, lt):
    m = len(word)
    width = hi - lo + nf
    ll = np.full((m, width), NEG)
    rel = np.empty(64, dtype=np.int64)
    for it in range(m):
        for e in range(max(0, lo - reach[word[it]]), hi):
            ll[it, e - lo + nf] = _word_ll(
                it,
                e=e,
                k=k,
                sign=sign,
                ks=ks,
                r_start=start,
                r_len=length,
                r_tab=tab,
                cols_c=cols_c,
                cols_k=cols_k,
                tables=tables,
                base=base,
                lu=lu,
                lb=lb,
                lt=lt,
                rel=rel,
            )
    out = np.empty(hi - lo)
    dp, new = np.empty(nf + 1), np.empty(nf + 1)
    for o in range(lo, hi):
        dp[:] = NEG
        dp[0] = 0.0
        it = 0
        while it < m:
            w = word[it]
            new[:] = NEG
            while it < m and word[it] == w:
                for s in range(reach[w] + 1):
                    if dp[s] > NEG and o - s >= 0:
                        v = dp[s] + ll[it, o - s - lo + nf]
                        if v > new[s + r[it]]:
                            new[s + r[it]] = v
                it += 1
            dp[:] = new
        out[o - lo] = dp.max()
    return out


@njit(cache=False)
def _sparse(offs, nf, k, sign, ks, word, r, start, length, tab, reach, cols_c, cols_k, tables, base, lu, lb, lt):
    m = len(word)
    rel = np.empty(64, dtype=np.int64)
    out = np.empty(len(offs))
    dp, new = np.empty(nf + 1), np.empty(nf + 1)
    # an item's score at key offset e is kept in slot e % (nf + 1), tagged with e; nearby sorted offsets reuse it
    seen, memo = np.full((m, nf + 1), -1, dtype=np.int64), np.empty((m, nf + 1))
    for j in range(len(offs)):
        o = offs[j]
        dp[:] = NEG
        dp[0] = 0.0
        it = 0
        while it < m:
            w = word[it]
            new[:] = NEG
            while it < m and word[it] == w:
                for s in range(reach[w] + 1):
                    if dp[s] > NEG and o - s >= 0:
                        e = o - s
                        slot = e % (nf + 1)
                        if seen[it, slot] != e:
                            seen[it, slot] = e
                            memo[it, slot] = _word_ll(
                                it,
                                e=e,
                                k=k,
                                sign=sign,
                                ks=ks,
                                r_start=start,
                                r_len=length,
                                r_tab=tab,
                                cols_c=cols_c,
                                cols_k=cols_k,
                                tables=tables,
                                base=base,
                                lu=lu,
                                lb=lb,
                                lt=lt,
                                rel=rel,
                            )
                        v = dp[s] + memo[it, slot]
                        if v > new[s + r[it]]:
                            new[s + r[it]] = v
                it += 1
            dp[:] = new
        out[j] = dp.max()
    return out


@cache
def _model(excl: int) -> tuple[np.ndarray, ...]:
    lu, lb, lt = (np.exp2(t) for t in r99._flat(excl=excl))
    sizes = [0, 0] + [lp.N ** (n - 1) for n in range(2, r99.TABLED + 1)]
    base = np.concatenate([[0], np.cumsum(sizes)])[:-1].astype(np.int64)
    tables = np.concatenate([r99.table(excl=excl, length=n) for n in range(2, r99.TABLED + 1)])
    return tables, base, lu, lb, lt


def programme(c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str, lo: int, hi: int, excl: int) -> np.ndarray:
    """Return #099's programme score at every offset in [lo, hi)."""
    sign, ks = r91.FORMS[form]
    it = items(c=c, widx=widx)
    nf = int((c == lp.F).sum())
    ndiff = len(c) - len(np.unique(widx))
    out = _chunk(lo, hi, nf, np.ascontiguousarray(k, dtype=np.int64), sign, ks, *it, *_model(excl=excl))
    return out / ndiff


def programme_at(
    c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str, offs: np.ndarray, excl: int
) -> np.ndarray:
    """Return #104's programme score at arbitrary offsets."""
    sign, ks = r91.FORMS[form]
    it = items(c=c, widx=widx)
    nf = int((c == lp.F).sum())
    ndiff = len(c) - len(np.unique(widx))
    out = _sparse(offs.astype(np.int64), nf, np.ascontiguousarray(k, dtype=np.int64), sign, ks, *it, *_model(excl=excl))
    return out / ndiff
