"""Round #202: the encoder adds k1, or k2 where k1 would repeat the previous rune, so doublets survive only where the
streams agree. Test 1 bounds each pair's agreement share by the pages' doublet rate; test 2 asks, per segment and
offset, whether every doublet sits at an agreement index. Plants under the same rule gate the run.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.two_stream_encoder
"""

import sys
import time
from itertools import combinations

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.chained_step_models import chained_nonzero_step as r179
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96

LO, HI, RATE_LEN, OFFSETS, MIN_K, PLANTS, GATE, SYNTH = 0.128, 0.265, 15_000, 4096, 5, 10, 9, 0.19


def streams() -> dict[str, np.ndarray]:
    """Return the candidate key streams mod 29 by name: keydiff families, solved text and r96 streams."""
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
    pv = np.array(lp.primes(lp.N), dtype=np.int64)
    out = {name: np.asarray(s, dtype=np.int64) % lp.N for name, s in keydiff.families().items()}
    out["solved text, indices"] = plain % lp.N
    out["solved text, prime values"] = pv[plain] % lp.N
    return out | {name: np.asarray(k, dtype=np.int64) % lp.N for name, k in sorted(r96.streams().items())}


def encipher(p: np.ndarray, *, k1: np.ndarray, k2: np.ndarray) -> np.ndarray:
    """Add k1, or k2 where k1 would repeat the previous ciphertext rune."""
    c = (p + k1[: len(p)]) % lp.N
    for i in range(1, len(p)):
        if c[i] == c[i - 1]:
            c[i] = (p[i] + k2[i]) % lp.N
    return c


def doublets(c: np.ndarray) -> np.ndarray:
    """Return the indices where a rune repeats its predecessor."""
    return np.flatnonzero(c[1:] == c[:-1]) + 1


def positions(eq: np.ndarray, *, d: np.ndarray, n: int) -> np.ndarray:
    """Return the offsets at which every doublet index of an n-rune segment lands on an agreement index."""
    top = min(OFFSETS, len(eq) - n + 1)
    if top <= 0:
        return np.array([], dtype=np.int64)
    return np.flatnonzero(eq[np.arange(top)[:, None] + d[None, :]].all(axis=1))


def main() -> None:
    """Run both agreement tests over every stream pair and offset on each segment, gated by plants."""
    rng = np.random.default_rng(202)
    t = time.time()
    keys = streams()
    names = list(keys)
    segs = {i: np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i in r179.SEGS}
    dbl = {i: doublets(c=c) for i, c in segs.items()}
    pairs = [(a, b, "shared offset") for a, b in combinations(names, 2)]
    pairs += [(a, a, f) for a in names for f in ("negation", "Atbash")]
    trials = len(pairs) * OFFSETS * len(segs)
    print(
        f"python {sys.version.split()[0]}; streams {len(keys)}; pairs {len(pairs)}; segment doublets "
        f"{ {i: len(d) for i, d in dbl.items()} }",
        flush=True,
    )

    def second(a: str, b: str, form: str) -> np.ndarray:
        match form:
            case "negation":
                return (-keys[a]) % lp.N
            case "Atbash":
                return lp.N - 1 - keys[a]
        n = min(len(keys[a]), len(keys[b]))
        return keys[b][:n]

    shares, passing = [], []
    for a, b, form in pairs:
        k2 = second(a=a, b=b, form=form)
        n = min(len(keys[a]), len(k2), RATE_LEN)
        share = float((keys[a][:n] == k2[:n]).mean())
        shares.append(share)
        if LO <= share <= HI:
            passing.append((a, b, form, share))
    shares = np.array(shares)
    print(
        f"test 1: agreement shares min {shares.min():.4f}, median {np.median(shares):.4f}, max {shares.max():.4f};"
        f" pairs inside {LO}-{HI}: {len(passing)} of {len(pairs)}; over 0.5: {(shares > 0.5).sum()} "
        f"({time.time() - t:.0f} s)",
        flush=True,
    )
    for a, b, form, share in passing[:40]:
        print(f"   inside the bound: {a} | {b} ({form}) a {share:.4f}")

    english = np.array([r for w in e6.english() for r in w], dtype=np.int64)
    found = 0
    for j in range(PLANTS):
        n = len(segs[int(rng.choice(list(segs)))])
        o = int(rng.integers(OFFSETS))
        fits = [row for row in passing if len(second(a=row[0], b=row[1], form=row[2])) >= n]
        if fits:
            a, b, form, share = fits[int(rng.integers(len(fits)))]
            k2 = second(a=a, b=b, form=form)
            k1 = keys[a][: len(k2)]
            o = int(rng.integers(min(OFFSETS, len(k2) - n + 1)))
        else:
            k1 = rng.integers(lp.N, size=OFFSETS + n)
            k2 = np.where(rng.random(len(k1)) < SYNTH, k1, (k1 + rng.integers(1, lp.N, size=len(k1))) % lp.N)
            a, b, form = "synthetic", "synthetic", f"a = {SYNTH}"
        s = int(rng.integers(len(english) - n))
        c = encipher(p=english[s : s + n], k1=k1[o:], k2=k2[o:])
        d = doublets(c=c)
        hit = len(d) >= MIN_K and o in positions(eq=k1 == k2, d=d, n=n)
        found += hit
        print(f"   plant {j}: {a} | {b} ({form}), {n} runes at offset {o}: doublets {len(d)}, found {hit}")
    gate = found >= GATE
    print(f"control: {found} of {PLANTS} plants found; gate {'passed' if gate else 'void'}", flush=True)

    hits, near = [], []
    for a, b, form, share in passing:
        k2 = second(a=a, b=b, form=form)
        eq = keys[a][: len(k2)] == k2
        for i, c in segs.items():
            k = len(dbl[i])
            if k < MIN_K:
                continue
            for o in positions(eq=eq, d=dbl[i], n=len(c)):
                fa = share**k * trials
                (hits if fa < 0.01 else near).append((a, b, form, i, int(o), k, fa))
    print(
        f"test 2 over {len(passing)} pairs: segments with every doublet at agreement indices {len(hits) + len(near)};"
        f" clearing a^k x {trials:,} < 0.01: {len(hits)} ({time.time() - t:.0f} s)"
    )
    for row in (hits + near)[:40]:
        print(
            f"   {'HIT' if row in hits else 'below line'}: {row[0]} | {row[1]} ({row[2]}) segment {row[3]} "
            f"offset {row[4]}: {row[5]} doublets, a^k x trials {row[6]:.3g}"
        )
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
