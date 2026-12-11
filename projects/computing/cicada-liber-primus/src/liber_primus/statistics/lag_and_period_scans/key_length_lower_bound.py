"""Roadmap #068: the Friedman lower bound on a repeating key's length per unsolved segment, with planted keys, and a
lag-coincidence scan for a repeating key that skips a letter whenever a ciphertext doublet would form.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.key_length_lower_bound
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp

KP = 1.77
SD_STREAMS = 2_000
PLANTS = 200
FRIEDMAN_PERIODS = (5, 13, 50, 200, 500)
FRIEDMAN_LENGTHS = (3_316, 12_956)
COVER = 0.95
LAGS = np.arange(2, 101)
SHUFFLES = 2_000
SKIP_PERIODS = (5, 8, 13, 20, 30, 50)
POWER = 0.8
ALPHA = 0.01
MIN_RUNES = 50


def ioc(x: np.ndarray) -> float:
    """Return the index of coincidence of a rune array."""
    c = np.bincount(x, minlength=lp.N)
    return float(lp.N * (c * (c - 1)).sum() / (len(x) * (len(x) - 1)))


def random_sd(n: int, *, rng) -> float:
    """Return the sd of the IoC over random streams of length n."""
    return float(np.std([ioc(rng.integers(0, lp.N, n)) for _ in range(SD_STREAMS)]))


def bound(x: np.ndarray, *, sd: float) -> float:
    """Return the smallest repeating-key period consistent with the IoC at two standard deviations."""
    return (KP - 1) / max(ioc(x) - 1 + 2 * sd, 1e-9)


def stretch(plain: np.ndarray, n: int, rng) -> np.ndarray:
    """Cut a random stretch of the plaintext."""
    s = int(rng.integers(0, len(plain) - n))
    return plain[s : s + n]


def friedman(segs, *, plain, rng) -> None:
    """Print the Friedman lower bound on the period per segment and pooled."""
    print(f"BU1 Friedman lower bound on a repeating key (kappa_p {KP}, two random sd):")
    pooled = np.array([r for i in segs for r in segs[i]])
    for name, x in [("LP2 pooled", pooled)] + [(f"segment {i}", x) for i, x in segs.items()]:
        sd = random_sd(len(x), rng=rng)
        print(f"   {name}: runes {len(x)}; IoC {ioc(x):.4f} (sd {sd:.4f}); period at least {bound(x, sd=sd):.0f}")
    valid = True
    for n in FRIEDMAN_LENGTHS:
        sd = random_sd(n, rng=rng)
        cells = []
        for p in FRIEDMAN_PERIODS:
            cover, est = 0, []
            for _ in range(PLANTS):
                c = (stretch(plain, n, rng) + np.resize(rng.integers(0, lp.N, p), n)) % lp.N
                cover += bound(c, sd=sd) <= p
                est.append((KP - 1) / max(ioc(c) - 1, 1e-9))
            valid &= cover / PLANTS >= COVER
            cells.append(f"{p}: covered {cover / PLANTS:.2f}, median estimate {np.median(est):.0f}")
        print(f"   planted at {n} runes: " + "; ".join(cells))
    print(f"   bound valid {valid}")


def skip_encipher(plain: np.ndarray, *, key: np.ndarray) -> np.ndarray:
    """Return the plaintext under a repeating key that advances one extra letter whenever a doublet would form."""
    out = np.empty(len(plain), int)
    j, prev = 0, -1
    for i, r in enumerate(plain):
        c = (r + key[j % len(key)]) % lp.N
        while c == prev:
            j += 1
            c = (r + key[j % len(key)]) % lp.N
        out[i], prev = c, c
        j += 1
    return out


def max_z(x: np.ndarray) -> float:
    """Return the largest lag coincidence z over the scanned lags."""
    f = np.bincount(x, minlength=lp.N) / len(x)
    s2 = float((f**2).sum())
    z = [((x[:-d] == x[d:]).sum() - (len(x) - d) * s2) / np.sqrt((len(x) - d) * s2) for d in LAGS]
    return float(max(z))


def skip_scan(segs, *, plain, rng) -> None:
    """Print the lag-coincidence scan per segment against its shuffle threshold."""
    q = 1 - ALPHA / len(segs)
    print(f"BU2 lag-coincidence scan, lags 2-100; per-segment threshold at quantile {q:.5f} of {SHUFFLES} shuffles:")
    for i, x in segs.items():
        top = float(np.quantile([max_z(rng.permutation(x)) for _ in range(SHUFFLES)], q))
        obs = max_z(x)
        power = {}
        for p in SKIP_PERIODS:
            hits = sum(
                max_z(skip_encipher(stretch(plain, len(x), rng), key=rng.integers(0, lp.N, p))) > top
                for _ in range(PLANTS)
            )
            power[p] = hits / PLANTS
        excluded = [p for p, w in power.items() if obs <= top and w >= POWER]
        print(
            f"   segment {i}: runes {len(x)}; max z {obs:.2f} (threshold {top:.2f}); present {obs > top}; "
            f"power {', '.join(f'{p} {w:.2f}' for p, w in power.items())}; excluded periods {excluded or 'none'}"
        )


def main() -> None:
    """Run the Friedman bound and the skip-rule lag scan."""
    rng = np.random.default_rng(3301)
    all_segs = lp.segments()
    segs = {i: np.array([r for w in all_segs[i][0] for r in w]) for i in lp.UNSOLVED}
    segs = {i: x for i, x in segs.items() if len(x) > MIN_RUNES}
    plain = np.array([r for w in e6.words(text=e6.body("pg1342.txt")) for r in w])
    print(f"python {sys.version.split()[0]}; segments {list(segs)}; plants {PLANTS}")
    friedman(segs=segs, plain=plain, rng=rng)
    skip_scan(segs=segs, plain=plain, rng=rng)


if __name__ == "__main__":
    main()
