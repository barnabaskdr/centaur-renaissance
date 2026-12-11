"""Roadmap #130: #114's sparse whole-segment programme with keys that skip on would-be doublets. The DP state is the
net key offset d (rune t reads key index o + t + d): an interrupter lowers it, a skip raises it, and a skip is
possible only where c(t) - c(t-1) = sign * ks * (k(j+1) - k(j)). The GPU's plain scores pick candidates; this
rescores them on the CPU.
"""

import numpy as np
from numba import njit

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import compiled_prefilter as r114
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs

NEG = -np.inf
# a candidate aligned after up to SLACK skips still reads the runes before them
SLACK, CANDIDATES = 8, 64
# states this many bits behind a word's best are dropped: halves the time, best score unchanged on 44 searches (#140)
BEAM = 60.0
TABLED = r99.TABLED


@njit(cache=False)
def _ll(st, n, c, kv, inter, sign, ks, tables, base, lu, lb, lt, rel):
    tabled = 2 <= n <= TABLED
    for i in range(n):
        if inter[i]:
            tabled = False
    if tabled:
        code, mult = 0, 1
        for i in range(n - 1):
            code += ((sign * (c[st + i + 1] - c[st + i]) - ks * (kv[i + 1] - kv[i])) % 29) * mult
            mult *= 29
        return tables[base[n] + code]
    prev, acc, free = -1, 0, 0
    for i in range(n):
        if inter[i]:
            rel[i] = -1
            continue
        if prev >= 0:
            acc += sign * ((c[st + i] - c[st + prev]) % 29) - ks * (kv[i] - kv[prev])
        rel[i] = acc % 29
        prev = i
        free += 1
    tot = 0.0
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
def _offsets(offs, starts, lens, c, k, sign, ks0, slack, skips, maxskip, nf, f, tables, base, lu, lb, lt, beam, signs):
    z, nk = nf + slack, len(k)
    width = z + maxskip + 1
    dp, new = np.empty(width), np.empty(width)
    rel, kv, inter = np.empty(64, np.int64), np.empty(64, np.int64), np.zeros(64, np.int64)
    ch, dd = np.empty(65, np.int64), np.empty(65, np.int64)
    out = np.empty(len(offs))
    for j in range(len(offs)):
        o = offs[j]
        dp[:] = NEG
        dp[z - slack : z + 1] = 0.0
        for w in range(len(starts)):
            st, n = starts[w], lens[w]
            new[:] = NEG
            for q in range(width * (2 if signs else 1)):
                # with signs, #157's second pass reads the word with the key's sign flipped
                s, ks = q % width, ks0 if q < width else -ks0
                # as #114: a word's start key index o + d, the index before its own interrupters, is never negative
                if dp[s] == NEG or o + s - z < 0:
                    continue
                # depth-first over each rune's choices: 0 plain, 1 interrupter (a cipher F), 2 skip (where eligible)
                depth, ch[0], dd[0] = 0, -1, s - z
                while depth >= 0:
                    if depth == n:
                        e = dd[n] + z
                        if 0 <= e < width:
                            v = dp[s] + _ll(
                                st,
                                n=n,
                                c=c,
                                kv=kv,
                                inter=inter,
                                sign=sign,
                                ks=ks,
                                tables=tables,
                                base=base,
                                lu=lu,
                                lb=lb,
                                lt=lt,
                                rel=rel,
                            )
                            if v > new[e]:
                                new[e] = v
                        depth -= 1
                        continue
                    ch[depth] += 1
                    if ch[depth] > 2:
                        depth -= 1
                        continue
                    t, d = st + depth, dd[depth]
                    idx = o + t + d
                    if ch[depth] == 0:
                        if idx < 0 or idx >= nk:
                            continue
                        inter[depth], kv[depth], dd[depth + 1] = 0, k[idx], d
                    elif ch[depth] == 1:
                        if c[t] != f:
                            continue
                        inter[depth], dd[depth + 1] = 1, d - 1
                    else:
                        if not skips or t == 0 or idx < 0 or idx + 1 >= nk:
                            continue
                        if (c[t] - c[t - 1] - sign * ks * (k[idx + 1] - k[idx])) % 29 != 0:
                            continue
                        inter[depth], kv[depth], dd[depth + 1] = 0, k[idx + 1], d + 1
                    depth += 1
                    ch[depth] = -1
            top = new.max()
            for s in range(width):
                if new[s] < top - beam:
                    new[s] = NEG
            dp[:] = new
        out[j] = dp.max()
    return out


def programme_at(
    c: np.ndarray,
    *,
    widx: np.ndarray,
    k: np.ndarray,
    form: str,
    offs: np.ndarray,
    excl: int,
    slack: int,
    skips: bool,
    signs: bool = False,
) -> np.ndarray:
    """Return the skip-aware score at each offset (#114's with no slack or skips); signs frees each word's key sign."""
    sign, ks = r91.FORMS[form]
    starts = np.flatnonzero(np.diff(widx, prepend=-1)).astype(np.int64)
    lens = np.diff(np.append(starts, len(widx))).astype(np.int64)
    if len(starts) != len(np.unique(widx)) or lens.max() > 64:
        raise ValueError("words must be contiguous runs of at most 64 runes")
    nf = int((c == lp.F).sum())
    out = _offsets(
        offs.astype(np.int64),
        starts,
        lens,
        np.ascontiguousarray(c, dtype=np.int64),
        np.ascontiguousarray(k, dtype=np.int64),
        sign,
        ks,
        slack,
        skips,
        len(c) // 12 + 8,
        nf,
        lp.F,
        *r114._model(excl=excl),
        BEAM,
        signs,
    )
    return out / (len(c) - len(starts))


def plain(
    family: str, c: np.ndarray, widx: np.ndarray, k: np.ndarray, form: str, excl: int, signs: bool = False
) -> np.ndarray:
    """Return the GPU's plain score at every offset: the 60-rune prefilter for a text, the whole segment if named."""
    n = len(k) - len(c)
    kx = gs.key(k=k)
    if family == "named":
        return gs.scores(c=c, widx=widx, k=kx, form=form, offs=np.arange(min(r95.OFFSETS, n)), excl=excl, signs=signs)
    a = slice(0, r99.PRE)
    return gs.scores(c=c[a], widx=widx[a], k=kx, form=form, offs=np.arange(n), excl=excl, signs=signs)


def _top(g: np.ndarray, *, m: int) -> np.ndarray:
    return np.argsort(-g, kind="stable")[:m]


def candidates(
    family: str,
    *,
    c: np.ndarray,
    widx: np.ndarray,
    k: np.ndarray,
    form: str,
    excl: int,
    scale: int,
    windows: int,
    signs: bool = False,
) -> np.ndarray:
    """Return the top offsets by the plain score; with two windows, also by the prefilter on runes 0-59 and 60-119."""
    m = CANDIDATES * scale
    picks = [_top(g=plain(family=family, c=c, widx=widx, k=k, form=form, excl=excl, signs=signs), m=m)]
    if windows == 2:
        n = min(r95.OFFSETS, len(k) - len(c)) if family == "named" else len(k) - len(c)
        kx, a, b = gs.key(k=k), slice(0, r99.PRE), slice(r99.PRE, 2 * r99.PRE)
        if family == "named":
            picks.append(
                _top(g=gs.scores(c=c[a], widx=widx[a], k=kx, form=form, offs=np.arange(n), excl=excl, signs=signs), m=m)
            )
        # window B's rune 60 reads the key past window A's runes less its cipher F runes, the most it can skip as free
        shift = r99.PRE - int((c[a] == lp.F).sum())
        g = gs.scores(c=c[b], widx=widx[b], k=kx, form=form, offs=np.arange(n) + shift, excl=excl, signs=signs)
        picks.append(_top(g=g, m=m))
    return np.unique(np.concatenate(picks))


def search_skip(
    family: str,
    c: np.ndarray,
    widx: np.ndarray,
    k: np.ndarray,
    excl: int,
    forms: tuple[str, ...],
    scale: int,
    windows: int,
    signs: bool = False,
) -> tuple[float, str]:
    """Return the best skip-aware whole-segment score over the forms and its offset."""
    best = (-99.0, "")
    for form in forms:
        offs = candidates(
            family=family, c=c, widx=widx, k=k, form=form, excl=excl, scale=scale, windows=windows, signs=signs
        )
        sc = programme_at(c=c, widx=widx, k=k, form=form, offs=offs, excl=excl, slack=SLACK, skips=True, signs=signs)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), f"{form} offset {int(offs[j])}")
    return best
