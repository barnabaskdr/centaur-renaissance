"""Roadmap #075.2: #074.1's time-seeded generators rerun with a skip-aware prefilter, the better of the no-skip 24-rune
decryption and every one-skip decryption at a position where the skip rule could have acted; controls as #074.1.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.unix_second_seeds_prefiltered
"""

import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_sweeps import unix_second_seeds as r74
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import skip_key_decoder as bs

PRE, TOP = r74.PRE, r74.TOP


def skip_score(c: np.ndarray, *, ks: np.ndarray, sign: int, model: lp.NGram) -> np.ndarray:
    """Return each key's best mean trigram score over no skip and one eligible skip in the first PRE runes."""
    lt = model.lt
    p0 = (c[None, :PRE] - sign * ks[:, :PRE]) % lp.N
    p1 = (c[None, :PRE] - sign * ks[:, 1 : PRE + 1]) % lp.N
    t0 = lt[p0[:, :-2], p0[:, 1:-1], p0[:, 2:]]
    t1 = lt[p1[:, :-2], p1[:, 1:-1], p1[:, 2:]]
    cs0 = np.c_[np.zeros(len(ks)), np.cumsum(t0, axis=1)]
    cs1 = np.c_[np.zeros(len(ks)), np.cumsum(t1, axis=1)]
    best = cs0[:, -1].copy()
    for s in range(1, PRE):
        if c[s] == c[s - 1]:
            continue
        ok = (p1[:, s] + sign * ks[:, s]) % lp.N == c[s - 1]
        if not ok.any():
            continue
        sc = cs0[:, max(s - 2, 0)] + cs1[:, -1] - cs1[:, min(s, PRE - 2)]
        if s >= 2:
            sc = sc + lt[p0[:, s - 2], p0[:, s - 1], p1[:, s]]
        if s <= PRE - 2:
            sc = sc + lt[p0[:, s - 1], p1[:, s], p1[:, s + 1]]
        best = np.where(ok, np.maximum(best, sc), best)
    return best / (PRE - 2)


def _batch(lo: int) -> dict:
    t = np.arange(lo, min(lo + r74.BATCH, r74.END + 1), dtype=np.int64)
    out = {}
    for name, ks in r74.streams(t, n=PRE + 1).items():
        for h, (_, c, cn) in enumerate(d2.CIPHERS):
            for sign in (1, -1):
                for kind, cc in (("real", np.array(c)), ("null", np.array(cn))):
                    sc = skip_score(c=cc, ks=ks, sign=sign, model=d2.MODEL)
                    top = np.argsort(-sc)[:TOP]
                    out[(name, h, sign, kind)] = (sc[top], t[top])
    return out


def controls(cut: dict, rng) -> None:
    """Plant skipping controls under the time-seeded streams and report how many clear the cut."""
    plain = [r for w in lp.plain_segments()[3] for r in w][: d2.HEAD]
    m = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    found, line, early = 0, 0, 0
    for j in range(r74.CONTROLS):
        name, seed, sign = r74.STREAMS[j % len(r74.STREAMS)], int(rng.integers(r74.START, r74.END + 1)), 1
        k = r74.full_key(name, seed=seed)
        draw = random.Random(j)
        c, jj = [], 0
        for pr in plain:
            x = (pr + sign * k[jj]) % lp.N
            jj += 1
            if c and x == c[-1] and draw.random() < 0.81:
                x = (pr + sign * k[jj]) % lp.N
                jj += 1
            c.append(x)
        early += _skips(c=c, k=k, plain=plain) >= 2
        pre = float(skip_score(c=np.array(c), ks=np.array([k[: PRE + 1]]), sign=sign, model=m)[0])
        ranks = pre >= max(cut[(name, h, sign, "real")] for h in range(len(d2.CIPHERS)))
        sc, _ = bs.decrypt(c, k=k, off=0, sign=sign, model=m)
        line += sc >= d2.HIT
        found += bool(ranks) and sc >= d2.HIT
    print(f"#075.2 controls {r74.CONTROLS}: beam reaches the line {line}; found through the prefilter and beam {found}")
    print(
        f"   found share {found / r74.CONTROLS:.2f}; controls with two or more skips in the first {PRE} runes {early}"
    )


def _skips(c: list[int], *, k: list[int], plain: list[int]) -> int:
    j, n = 0, 0
    for i in range(PRE):
        if (plain[i] + k[j]) % lp.N != c[i]:
            j += 1
            n += 1
        j += 1
    return n


def main() -> None:
    """Verify, prefilter every time seed on the heads, then decrypt the best and report."""
    print(f"python {sys.version.split()[0]}; seeds {r74.END - r74.START + 1}; heads {len(d2.CIPHERS)}; prefix {PRE}")
    ok = r74.verify()
    best: dict = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for part in pool.map(_batch, range(r74.START, r74.END + 1, r74.BATCH)):
            for key, (sc, t) in part.items():
                if key[0] not in ok:
                    continue
                s0, t0 = best.get(key, (np.array([]), np.array([], np.int64)))
                s1, t1 = np.r_[s0, sc], np.r_[t0, t]
                top = np.argsort(-s1)[:TOP]
                best[key] = (s1[top], t1[top])
    cut = {k: float(v[0].min()) for k, v in best.items()}
    items = [(*k, int(t), float(s)) for k, (ss, ts) in best.items() for s, t in zip(ss, ts, strict=True)]
    print(f"#075.2 prefilter done; beam decryptions {len(items)}")
    sys.stdout.flush()
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(r74._beam, items, chunksize=64))
    real = [r for r in rows if r[4] == "real"]
    null = [r for r in rows if r[4] == "null"]
    rmax, nmax = max(r[0] for r in real), max(r[0] for r in null)
    print(f"#075.2 real max {rmax:.3f}, null max {nmax:.3f}; real hits {sum(r[0] >= d2.HIT for r in real)}")
    print(f"   null hits {sum(r[0] >= d2.HIT for r in null)}; trials clause {rmax > nmax}")
    for r in sorted(real, key=lambda r: -r[0])[:5]:
        print(f"   {r[0]:.3f} {r[1]} | segment {r[2]} sign {r[3]:+d} seed {r[5]} (prefilter {r[6]:.3f}) :: {r[7]}")
    controls(cut=cut, rng=np.random.default_rng(3301))


if __name__ == "__main__":
    main()
