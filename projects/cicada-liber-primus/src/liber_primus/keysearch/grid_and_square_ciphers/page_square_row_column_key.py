"""Roadmap #015.21: the 2016 hint points at transcription page 48, an 11 x 11 square whose top row and left column sum
to the hint image's pixels and whose centred 5 x 5 border sums to its payload size. Its block borders are tried as
repeating keys on every unsolved segment under the skip and F rules, and its reading orders against 1,000 shuffles.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.page_square_row_column_key
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.provenance import tool_quirks as p2
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

N = lp.N
PAGE = 48
SHUFFLES = 1000
VALUES = np.array(lp.primes(N))
PHI = VALUES - 1
BEAM = 8


def square() -> np.ndarray:
    """Return page 48 as an 11 x 11 array of rune indices."""
    return np.array(t3.runes(t3.pages()[PAGE][1])).reshape(11, 11)


def border(m: np.ndarray) -> list[int]:
    """Return a block's border clockwise from its top-left corner."""
    k = len(m)
    if k == 1:
        return [int(m[0, 0])]
    return [int(x) for x in (*m[0], *m[1:, -1], *m[-1, -2::-1], *m[-2:0:-1, 0])]


def keys(m: np.ndarray) -> dict[str, list[int]]:
    """Return the border and block repeating keys of the square."""
    blocks = {f"centred {k}x{k}": (5 - k // 2, 5 - k // 2, k) for k in (3, 5, 7, 9, 11)}
    blocks |= {"8x8 at 2,3": (2, 3, 8), "5x5 at 2,5": (2, 5, 5)}
    out = {}
    for name, (i, j, k) in blocks.items():
        ring = border(m[i : i + k, j : j + k])
        n = len(ring)
        starts = [0, k - 1, 2 * (k - 1), 3 * (k - 1)]  # the four corners along the clockwise ring
        for s in starts:
            for way, seq in (
                ("cw", ring[s:] + ring[:s]),
                ("acw", (ring[s:] + ring[:s])[:1] + (ring[s:] + ring[:s])[:0:-1]),
            ):
                for val, f in (
                    ("index", lambda x: x),
                    ("value", lambda x: VALUES[x] % N),
                    ("phi", lambda x: PHI[x] % N),
                ):
                    kk = [int(f(x)) for x in seq][:n]
                    out[f"{name} corner {s} {way} {val}"] = kk
                    out[f"{name} corner {s} {way} {val} atbash"] = [N - 1 - x for x in kk]
    return out


def f_rule(c: np.ndarray, *, k: list[int], sign: int) -> np.ndarray:
    """Decrypt at every key offset, holding the key at every ciphertext F (a tool never outputting an enciphered F)."""
    kk = np.array(k)
    j = np.cumsum(c != lp.F) - 1
    idx = (j[None, :] + np.arange(len(kk))[:, None]) % len(kk)
    p = (c[None, :] - sign * kk[idx]) % N
    return np.where(c[None, :] == lp.F, lp.F, p)


def best_f(c: np.ndarray, *, k: list[int], model: lp.NGram) -> float:
    """Return the best F-rule score: the two best offsets per sign from a 30-rune no-hold prefilter, then the beam."""
    best = -99.0
    for sign in (1, -1):
        pre = model.score_batch(plain_all(c=c[: k1.PRE], k=k, sign=sign))
        for off in np.argsort(-pre)[: k1.KW_TOP]:
            kk = k[int(off) :] + k[: int(off)]
            p, _ = lp.beam_decrypt(cipher=[int(x) for x in c], sign=sign, shift=0, key=kk, model=model, width=BEAM)
            best = max(best, float(model.score(p)))
    return best


def _work_f(item: tuple[str, list[int]]) -> list[tuple]:
    name, k = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        rows.append(
            (best_f(np.array(c), k=k, model=d2.MODEL), best_f(np.array(cn), k=k, model=d2.MODEL), name, i, "F rule")
        )
    return rows


def readings(m: np.ndarray) -> dict[str, np.ndarray]:
    """Return the square read in each order: rows, columns, boustrophedon, diagonals."""
    out = {"rows": m.ravel(), "columns": m.T.ravel()}
    out["boustrophedon rows"] = np.concatenate([r if i % 2 == 0 else r[::-1] for i, r in enumerate(m)])
    out["boustrophedon columns"] = np.concatenate([r if i % 2 == 0 else r[::-1] for i, r in enumerate(m.T)])
    for name, mm in (("diagonals", m), ("antidiagonals", m[:, ::-1])):
        out[name] = np.concatenate([np.diagonal(mm, d) for d in range(10, -11, -1)])
    for corner in range(4):
        for cw in (True, False):
            r = np.rot90(m, k=corner)
            out[f"spiral {corner} {'cw' if cw else 'acw'}"] = np.array(border_spiral(r if cw else r.T))
    return out


def border_spiral(m: np.ndarray) -> list[int]:
    """Return the values of a square read as an inward border spiral."""
    out = []
    while m.size:
        out += list(m[0])
        m = np.rot90(m[1:], k=1)
    return [int(x) for x in out]


def square_best(m: np.ndarray, *, ks: list[list[int]]) -> tuple[float, str]:
    """Return the best score and decrypt of the square readings under the keys."""
    best = (-99.0, "")
    for rname, c in readings(m).items():
        for n, k in enumerate(ks):
            for sign in (1, -1):
                for rule, p in (
                    ("every cipher F held", f_rule(c=c, k=k, sign=sign)),
                    ("no hold", plain_all(c=c, k=k, sign=sign)),
                ):
                    s = d2.MODEL.score_batch(p)
                    if s.max() > best[0]:
                        best = (
                            float(s.max()),
                            f"{rname} key {n} sign {sign:+d} {rule} :: {lp.latin(p[s.argmax()][:30])}",
                        )
    return best


def plain_all(c: np.ndarray, *, k: list[int], sign: int) -> np.ndarray:
    """Return the decrypts of a reading under every cyclic shift of a key."""
    kk = np.array(k)
    idx = (np.arange(len(c))[None, :] + np.arange(len(kk))[:, None]) % len(kk)
    return (c[None, :] - sign * kk[idx]) % N


def _work_null(seed: int) -> float:
    m = square()
    rng = np.random.default_rng(seed)
    return square_best(m=rng.permutation(m.ravel()).reshape(11, 11), ks=all_keys(m))[0]


def all_keys(m: np.ndarray) -> list[list[int]]:
    """Return the square keys plus the primer and prime-residue keys."""
    primes = np.array(lp.primes(2000))
    extra = [
        p2.key_runes("DIVINITY"),
        p2.key_runes("FIRFUMFERENFE"),
        list(primes[:121] % N),
        list((primes[:121] - 1) % N),
    ]
    return list(keys(m).values()) + [[int(x) for x in k] for k in extra]


def main() -> None:
    """Check the page sums, then try the keys on every segment and against shuffled squares."""
    m = square()
    v = VALUES[m]
    print(
        f"python {sys.version.split()[0]}; page {PAGE}: top {v[0].sum()}, left {v[:, 0].sum()}, centred 5x5 border "
        f"{sum(VALUES[border(m[3:8, 3:8])])}; segments {len(d2.CIPHERS)}; hit at ≥ {k1.HIT}"
    )
    ks = keys(m)
    ctrl = k1.controls()["K5"]
    segs = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    held_out = lp.NGram([x for n, x in enumerate(segs) if n != 3])
    plain = segs[3][: k1.HEAD]
    key = ks["centred 5x5 corner 0 cw index"]
    planted = [(p + key[j % len(key)]) % N for j, p in enumerate([x for x in plain if x != lp.F])]
    it = iter(planted)
    planted_c = np.array([lp.F if x == lp.F else next(it) for x in plain])
    print(
        f"keys {len(ks)}; K5 control {ctrl:.3f}; F-rule control {best_f(c=planted_c, k=key, model=held_out):.3f}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, ks.items()) for r in rs]
        k1.report(label=f"T21 square borders as repeating keys, skip rule ({len(ks)})", rows=rows, ctrl=ctrl)
        rows = [r for rs in pool.map(_work_f, ks.items()) for r in rs]
        k1.report(label=f"T21 square borders as repeating keys, F rule ({len(ks)})", rows=rows, ctrl=ctrl)
        real = square_best(m=m, ks=all_keys(m))
        null = np.array(list(pool.map(_work_null, range(SHUFFLES), chunksize=20)))
    print(
        f"T21 page readings: real best {real[0]:.3f} ({real[1]}); shuffled max {null.max():.3f}, "
        f"95th pct {np.percentile(null, 95):.3f}; hit {real[0] >= k1.HIT and real[0] > null.max()}"
    )


if __name__ == "__main__":
    main()
