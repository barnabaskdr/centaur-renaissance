"""Round #194: a cipher-type classifier on the unsolved runes. Eight ACA-style features per text; fourteen families
simulated on runeglish Pride and Prejudice at each unit's length; a family admits a unit when every feature sits
inside the family's 0.5-99.5% range; each family must admit at least 90% of its held-out simulations.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.cipher_type_classifier
"""

import sys
import time

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp

SIMS, HELD, GATE, SKIP = 200, 50, 0.9, 0.81
FEATURES = ("IoC", "max column IoC", "doublets", "lag-2", "bigram IoC", "trigram repeats", "difference IoC", "odd")


def ioc(c: np.ndarray, m: int) -> float:
    """Return the index of coincidence of c over an alphabet of m symbols."""
    n = np.bincount(c, minlength=m)
    return float((n * (n - 1)).sum() / (len(c) * (len(c) - 1)) * m)


def features(c: np.ndarray, *, m: int = lp.N) -> np.ndarray:
    """Return the eight ACA-style features of a rune text, with periodic IoC over periods 2 to 30."""
    n = len(c)
    cols = []
    for p in range(2, 31):
        k = np.bincount((np.arange(n) % p) * m + c, minlength=p * m).reshape(p, m)
        t = k.sum(axis=1)
        cols.append(((k * (k - 1)).sum(axis=1) / (t * (t - 1))).mean() * m)
    bi = c[:-1] * m + c[1:]
    tri = (c[:-2] * m + c[1:-1]) * m + c[2:]
    order = np.argsort(bi, kind="stable")
    same = bi[order][1:] == bi[order][:-1]
    gaps = np.diff(order)[same]
    return np.array(
        [
            ioc(c=c, m=m),
            max(cols),
            (c[1:] == c[:-1]).mean(),
            (c[2:] == c[:-2]).mean(),
            ioc(c=bi, m=m**2) * m,
            (len(tri) - len(np.unique(tri))) / n * 1000,
            ioc(c=(c[1:] - c[:-1]) % m, m=m),
            (gaps % 2 == 1).mean() if len(gaps) else 0.5,
        ]
    )


def skipped(p: np.ndarray, rng: np.random.Generator, share: float) -> np.ndarray:
    """Encipher p with a random-shift stream that skips a doublet with the given share."""
    out = np.empty_like(p)
    for i, x in enumerate(p):
        y = (x + rng.integers(lp.N)) % lp.N
        if i and y == out[i - 1] and rng.random() < share:
            while y == out[i - 1]:
                y = (x + rng.integers(lp.N)) % lp.N
        out[i] = y
    return out


def autokey(p: np.ndarray, *, rng: np.random.Generator, cipher: bool) -> np.ndarray:
    """Encipher p under a five-rune primer autokey that extends with cipher or plain runes."""
    out = np.empty_like(p)
    key = list(rng.integers(lp.N, size=5))
    for i, x in enumerate(p):
        out[i] = (x + key[i]) % lp.N
        key.append(out[i] if cipher else x)
    return out


def columnar(p: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """Return p after a columnar transposition of random width 7 to 14."""
    w = int(rng.integers(7, 15))
    return np.concatenate([p[j::w] for j in rng.permutation(w)])


def encipher(family: str, *, p: np.ndarray, other: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate one cipher family on plaintext p, using other where a second text is needed."""
    n = len(p)
    period = int(rng.integers(5, 21))
    k = np.resize(rng.integers(lp.N, size=period), n)
    match family:
        case "plain":
            return p
        case "shift":
            return (p + rng.integers(1, lp.N)) % lp.N
        case "Atbash":
            return lp.N - 1 - p
        case "Vigenère":
            return (p + k) % lp.N
        case "Beaufort":
            return (k - p) % lp.N
        case "Quagmire":
            return rng.permutation(lp.N)[(p + k) % lp.N]
        case "running key":
            return (p + other) % lp.N
        case "plaintext autokey":
            return autokey(p=p, rng=rng, cipher=False)
        case "ciphertext autokey":
            return autokey(p=p, rng=rng, cipher=True)
        case "φ(prime)":
            return (p - np.array([lp.phi(q) for q in lp.primes(n)]) % lp.N) % lp.N
        case "random key":
            return skipped(p=p, rng=rng, share=0)
        case "random key, 81% skip":
            return skipped(p=p, rng=rng, share=SKIP)
        case "homophonic redraw":
            return skipped(p=p, rng=rng, share=1)
        case "columnar":
            return columnar(p=p, rng=rng)
    raise ValueError(family)


FAMILIES = (
    "plain",
    "shift",
    "Atbash",
    "Vigenère",
    "Beaufort",
    "Quagmire",
    "running key",
    "plaintext autokey",
    "ciphertext autokey",
    "φ(prime)",
    "random key",
    "random key, 81% skip",
    "homophonic redraw",
    "columnar",
)


def main() -> None:
    """Simulate every family on runeglish text per unit length and print which admit each unit."""
    rng = np.random.default_rng(194)
    t = time.time()
    english = np.array([r for w in e6.english() for r in w])
    segs = lp.segments()
    units = {f"segment {i}": np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED}
    units = {k: v for k, v in units.items() if len(v) >= 200}
    units["whole stream"] = np.concatenate(list(units.values()))
    lengths = sorted({len(v) for v in units.values()})
    print(
        f"python {sys.version.split()[0]}; english {len(english)} runes; units {[(k, len(v)) for k, v in units.items()]}"
    )

    def sample(family: str, n: int) -> np.ndarray:
        a, b = rng.integers(len(english) - n, size=2)
        return features(c=encipher(family=family, p=english[a : a + n], other=english[b : b + n], rng=rng))

    ranges = {}
    for n in lengths:
        for f in FAMILIES:
            x = np.array([sample(family=f, n=n) for _ in range(SIMS)])
            ranges[f, n] = np.percentile(x, (0.5, 99.5), axis=0)
        print(f"   ranges at length {n}: {time.time() - t:.0f} s", flush=True)

    def admits(f: str, *, x: np.ndarray, n: int) -> np.ndarray:
        lo, hi = ranges[f, n]
        return (x >= lo) & (x <= hi)

    gate = True
    for f in FAMILIES:
        own = 0
        for _ in range(HELD):
            n = int(rng.choice(lengths))
            own += admits(f=f, x=sample(family=f, n=n), n=n).all()
        gate &= own >= GATE * HELD
        print(f"   control {f}: admits {own} of {HELD} held-out", flush=True)
    print(f"gate: {'passed' if gate else 'void'}")
    real = {k: features(c=v) for k, v in units.items()}
    for k, x in real.items():
        print(f"   {k} features {dict(zip(FEATURES, np.round(x, 4).tolist(), strict=True))}")
    for f in FAMILIES:
        segs_in = [k for k, x in real.items() if k != "whole stream" and admits(f=f, x=x, n=len(units[k])).all()]
        whole = admits(f=f, x=real["whole stream"], n=len(units["whole stream"]))
        fails = {}
        for k, x in real.items():
            for name, ok in zip(FEATURES, admits(f=f, x=x, n=len(units[k])), strict=True):
                fails[name] = fails.get(name, 0) + (not ok)
        print(
            f"   {f}: admits {len(segs_in)} of {len(units) - 1} segments; whole stream {bool(whole.all())}; "
            f"features failed (units) { ({k: v for k, v in fails.items() if v}) }"
        )
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
