"""Round #445: a Burrows–Wheeler layer on a segment. c = BWT(x) needs a single-cycle last-to-front map, or a sentinel
making one, so candidates x are few. y = BWT(c) as a doublet-free stage shows few doublets. c = BWT(p) + k keeps
long runs in c − k, so a beam counts them. Word marks are taken as cosmetic: a BWT would scatter any real word.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.burrows_wheeler_layer
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.outside_key_sources import report
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, tokens

N, SKIP, COPIES, PLANTS, HEAD, WIDTH = lp.N, 0.81, 200, 10, 200, 4


def bwt(s: list[int], *, sentinel: bool) -> list[int]:
    """Last column of the sorted rotations; runes are shifted up 1 so a sentinel sorts first, and 0 marks it."""
    x = bytes(r + 1 for r in s) + (b"\0" if sentinel else b"")
    d, n = x + x, len(x)
    return [d[i + n - 1] - 1 for i in sorted(range(n), key=lambda i: d[i : i + n])]


@njit(cache=True)
def cycles(last):
    """Return the cycle count of the last-to-front map for a BWT last column."""
    t, seen, out = np.argsort(last, kind="mergesort"), np.zeros(len(last), np.bool_), 0
    for i in range(len(last)):
        if not seen[i]:
            out += 1
            while not seen[i]:
                seen[i] = True
                i = t[i]
    return out


@njit(cache=True)
def sentinels(c):
    """Positions where a sentinel inserted into c as a last column makes one cycle."""
    n, out = len(c), []
    y = np.zeros(n + 1, np.int64)
    for t in range(n + 1):
        y[:t], y[t], y[t + 1 :] = c[:t] + 1, 0, c[t:] + 1
        if cycles(y) == 1:
            out.append(t)
    return out


def invert(c: list[int], *, t: int) -> list[int]:
    """The string whose sentinel BWT is c with the sentinel at position t."""
    y = np.array([*c[:t], -1, *c[t:]], dtype=np.int64)
    order, i, out = np.argsort(y, kind="stable"), t, []
    for _ in range(len(c)):
        i = int(order[i])
        out.append(int(y[i]))
    return out


@njit(cache=True)
def runs(c, k, offsets, sign, lu):
    """Best share of runes equal to the last, over the entry offset, a would-be doublet skip free at any match."""
    best, at, n = -1.0, 0, len(c)
    for off in range(offsets):
        sc, jj, pv = np.zeros(WIDTH), np.zeros(WIDTH, np.int64), np.full(WIDTH, -1)
        jj[0] = off
        live = 1
        ns, nj, np2 = np.zeros(2 * WIDTH), np.zeros(2 * WIDTH, np.int64), np.zeros(2 * WIDTH, np.int64)
        for i in range(n):
            m = 0
            for t in range(live):
                j = jj[t]
                r = (c[i] - sign * k[j]) % N
                ns[m], nj[m], np2[m] = sc[t] + (r == pv[t]), j + 1, r
                m += 1
                if i and c[i] != c[i - 1]:
                    q = (c[i] - sign * k[j + 1]) % N
                    if (q + sign * k[j]) % N == c[i - 1]:
                        ns[m], nj[m], np2[m] = sc[t] + (q == pv[t]), j + 2, q
                        m += 1
            order = np.argsort(-ns[:m])[:WIDTH]
            live = len(order)
            for t in range(live):
                o = order[t]
                sc[t], jj[t], pv[t] = ns[o], nj[o], np2[o]
        if sc[0] / n > best:
            best, at = sc[0] / n, off
    return best, at


def encipher(plain: list[int], *, k: np.ndarray, off: int, rng: np.random.Generator) -> list[int]:
    """Encipher plain under key k from offset off, skipping doublets at rate SKIP."""
    j, c = off, []
    for p in plain:
        r = (p + int(k[j])) % N
        j += 1
        while c and r == c[-1] and rng.random() < SKIP:
            r = (p + int(k[j])) % N
            j += 1
        c.append(r)
    return c


def doublets(s: list[int]) -> int:
    """Return the number of adjacent equal pairs in s."""
    return sum(a == b for a, b in itertools.pairwise(s))


def _forward(item: tuple) -> tuple:
    i, c, seed = item
    rng, out = np.random.default_rng(seed), {}
    a = np.array(c, dtype=np.int64)
    for sentinel in (False, True):
        null = np.array([doublets(bwt(dshuffle(a, rng=rng), sentinel=sentinel)) for _ in range(COPIES)])
        y = bwt(c, sentinel=sentinel)
        out[sentinel] = (doublets(y), round(float((doublets(y) - null.mean()) / null.std()), 2), int(null.min()))
    return i, len(c), out, cycles(a + 1), sentinels(a)


def _heads(item: tuple) -> list[tuple]:
    name, i, x, seed, ks = item
    rng = np.random.default_rng(seed)
    head = x[:HEAD]
    real, null = (
        search(c=head, keys=ks, model=d2.MODEL),
        search(c=dshuffle(np.array(head), rng=rng), keys=ks, model=d2.MODEL),
    )
    return [(real[k][0], null[k][0], f"{name}, {k}", i, real[k][1]) for k in real]


def _runs(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    c, cn, rows = np.array(c, dtype=np.int64), np.array(cn, dtype=np.int64), []
    for key, k in ks.items():
        offs = OFFSETS if key in ("phi(p_n)", "p_n") else len(runes(key))
        for sign in (1, -1):
            r, at = runs(c, k, offs, sign, d2.MODEL.lu)
            rows.append(
                (float(r), float(runs(cn, k, offs, sign, d2.MODEL.lu)[0]), f"{key}, sign {sign:+d}", i, f"offset {at}")
            )
    return rows


def main() -> None:
    """Test BWT layer candidates, doublet counts of BWT(c) and beam runs on the real segments."""
    ks = keys()
    rng = np.random.default_rng(445)
    print(f"python {sys.version.split()[0]}; streams {len(ks)}", flush=True)
    s = rng.integers(0, N, 40).tolist()
    if (
        not invert(
            bwt(s, sentinel=True)[: (t := bwt(s, sentinel=True).index(-1))] + bwt(s, sentinel=True)[t + 1 :], t=t
        )
        == s
    ):
        raise ValueError(
            "failed check: invert(bwt(s, sentinel=True)[:(t := bwt(s, sentinel=True).index(-1))] + bwt(s, sentinel=True)[t + 1:], t=t) == s"
        )
    k = ks["phi(p_n)"]
    text = [
        r
        for b in PROSE[:2]
        for w in tokens((lp.RAW / "gutenberg" / f"{b}.txt").read_text(encoding="utf-8"))[0]
        for r in runes(w)
    ]
    fractions = []
    for _ in range(PLANTS):
        at, off = int(rng.integers(0, len(text) - 1500)), int(rng.integers(0, 4000))
        fractions.append(
            float(
                runs(
                    np.array(
                        encipher(bwt(text[at : at + 1500], sentinel=False), k=k, off=off, rng=rng), dtype=np.int64
                    )[:HEAD],
                    k,
                    4001,
                    1,
                    d2.MODEL.lu,
                )[0]
            )
        )
    print(f"run plants: {sorted(round(f, 3) for f in fractions)}", flush=True)
    flat = rng.integers(0, N, HEAD)
    flat[1:][flat[1:] == flat[:-1]] = (flat[1:][flat[1:] == flat[:-1]] + 1) % N
    print(
        f"run chance, flat head: {max(float(runs(flat.astype(np.int64), k, OFFSETS, s_, d2.MODEL.lu)[0]) for s_ in (1, -1)):.3f}",
        flush=True,
    )
    wins = []
    for _ in range(PLANTS):
        at = int(rng.integers(0, len(PLAIN[3]) - HEAD))
        y = encipher(PLAIN[3][at : at + HEAD] + PLAIN[3][:300], k=k, off=int(rng.integers(0, 4000)), rng=rng)
        spots = sentinels(np.array(y, dtype=np.int64))
        if len(spots):
            c = invert(y, t=int(spots[0]))
            if not bwt(c, sentinel=True).index(-1) == int(spots[0]):
                raise ValueError("failed check: bwt(c, sentinel=True).index(-1) == int(spots[0])")
            back = [r for r in bwt(c, sentinel=True) if r >= 0]
            wins.append(search(c=back[:HEAD], keys={"phi(p_n)": k}, model=HELD)["phi(p_n), sign +1"][0])
    print(f"sentinel plants: {sorted(round(w, 3) for w in wins)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    segs = {i: [r for w in lp.segments()[i][0] for r in w] for i, _, _ in d2.CIPHERS}
    jobs, spare = [], 445
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, n, out, cyc, spots in pool.map(_forward, [(i, c, 445 + i) for i, c in segs.items()]):
            print(f"segment {i} ({n}): cycles {cyc}; sentinel spots {len(spots)}; BWT doublets {out}", flush=True)
            for t in list(spots)[:8]:
                spare += 1
                jobs.append((f"x, spot {t}", i, invert(segs[i], t=int(t)), spare, ks))
            for sentinel in (False, True):
                spare += 1
                y = [r for r in bwt(segs[i], sentinel=sentinel) if r >= 0]
                jobs.append((f"BWT(c) sentinel {sentinel}", i, y, spare, ks))
        rows = [r for part in pool.map(_heads, jobs) for r in part]
        rr = [r for part in pool.map(_runs, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    report(label=f"#445 heads under a BWT layer ({len(rows)} searches)", rows=rows, ctrl=max(wins))
    top = max(rr, key=lambda r: r[0])
    print(
        f"#445 runs: searches {len(rr)}; real max {top[0]:.3f} ({top[2]}, segment {top[3]} {top[4]}); null max {max(r[1] for r in rr):.3f}"
    )


if __name__ == "__main__":
    main()
