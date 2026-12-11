"""Roadmap #069: an empirical lower bound on a repeating key's period from planted keys, a lag scan summed over each
period's multiples for a key that skips at would-be doublets, and the IoC length estimate under that skip rule.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.key_period_bounds
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.statistics.lag_and_period_scans import key_length_lower_bound as bu

PLANTS = 200
GRID = list(range(2, 31)) + list(range(35, 101, 5)) + list(range(120, 1001, 20))
EXCLUDE = 0.05
CONTROLS = 20
CONTROL_PERIODS = (50, 200)
CONTROL_SEGMENT = 15
CONTROL_PASS = 19
ESTIMATE_PERIODS = (5, 13, 50, 200, 500)
ESTIMATE_LENGTH = 3_316
TRACKS = 1.5


def plant(plain: np.ndarray, n: int, p: int, rng) -> np.ndarray:
    """Encipher a plaintext stretch under a random repeating key of period p."""
    return (bu.stretch(plain, n, rng) + np.resize(rng.integers(0, lp.N, p), n)) % lp.N


def empirical_bound(x: np.ndarray, *, plain: np.ndarray, rng) -> int:
    """Return the largest grid period below which every grid period is excluded by planted IoCs."""
    target = bu.ioc(x)
    last = 1
    for p in GRID:
        share = np.mean([bu.ioc(plant(plain, len(x), p, rng)) <= target for _ in range(PLANTS)])
        if share >= EXCLUDE:
            return last
        last = p
    return last


def bounds(segs, plain, rng) -> None:
    """Print the empirical period bound per segment and pooled."""
    print(f"BV1 empirical bound: grid {GRID[0]}-{GRID[-1]} ({len(GRID)} periods), {PLANTS} plants each")
    pooled = np.array([r for x in segs.values() for r in x])
    for name, x in [("LP2 pooled", pooled)] + [(f"segment {i}", x) for i, x in segs.items()]:
        b = empirical_bound(x, plain=plain, rng=rng)
        print(f"   {name}: runes {len(x)}; IoC {bu.ioc(x):.4f}; every period up to {b} excluded")
    n = len(segs[CONTROL_SEGMENT])
    valid = True
    for p in CONTROL_PERIODS:
        got = [empirical_bound(plant(plain, n, p, rng), plain=plain, rng=rng) for _ in range(CONTROLS)]
        ok = sum(b <= p for b in got)
        valid &= ok >= CONTROL_PASS
        med = np.median(got)
        print(f"   control period {p} at {n} runes: bound at or below it in {ok} of {CONTROLS}; median {med:.0f}")
    print(f"   bound valid {valid}")


def summed(x: np.ndarray) -> float:
    """Return the largest summed lag z over the multiples of each period."""
    f = np.bincount(x, minlength=lp.N) / len(x)
    s2 = float((f**2).sum())
    z = {int(d): ((x[:-d] == x[d:]).sum() - (len(x) - d) * s2) / np.sqrt((len(x) - d) * s2) for d in bu.LAGS}
    return max(sum(z[d] for d in range(p, 101, p)) / np.sqrt(len(range(p, 101, p))) for p in range(2, 51))


def summed_scan(segs, *, plain, rng) -> None:
    """Print the summed lag scan per segment against its shuffle threshold."""
    q = 1 - bu.ALPHA / len(segs)
    print(f"BV2 summed lag scan, periods 2-50; per-segment threshold at quantile {q:.5f} of {bu.SHUFFLES} shuffles:")
    for i, x in segs.items():
        top = float(np.quantile([summed(rng.permutation(x)) for _ in range(bu.SHUFFLES)], q))
        obs = summed(x)
        power = {}
        for p in bu.SKIP_PERIODS:
            hits = sum(
                summed(bu.skip_encipher(bu.stretch(plain, len(x), rng), key=rng.integers(0, lp.N, p))) > top
                for _ in range(bu.PLANTS)
            )
            power[p] = hits / bu.PLANTS
        excluded = [p for p, w in power.items() if obs <= top and w >= bu.POWER]
        print(
            f"   segment {i}: S {obs:.2f} (threshold {top:.2f}); present {obs > top}; "
            f"power {', '.join(f'{p} {w:.2f}' for p, w in power.items())}; excluded periods {excluded or 'none'}"
        )


def skip_estimate(plain, *, rng) -> None:
    """Print the IoC length estimate under the skip rule per period."""
    print(f"BV3 IoC length estimate under the skip rule at {ESTIMATE_LENGTH} runes (median, interquartile):")
    tracks = True
    for p in ESTIMATE_PERIODS:
        est = [
            (bu.KP - 1)
            / max(
                bu.ioc(bu.skip_encipher(bu.stretch(plain, ESTIMATE_LENGTH, rng), key=rng.integers(0, lp.N, p))) - 1,
                1e-9,
            )
            for _ in range(PLANTS)
        ]
        lo, mid, hi = np.percentile(est, [25, 50, 75])
        tracks &= 1 / TRACKS <= mid / p <= TRACKS
        print(f"   period {p}: median {mid:.0f} ({lo:.0f} to {hi:.0f})")
    print(f"   estimate tracks the period {tracks}")


def main() -> None:
    """Run the empirical bound, the summed scan and the skip estimate."""
    rng = np.random.default_rng(3301)
    all_segs = lp.segments()
    segs = {i: np.array([r for w in all_segs[i][0] for r in w]) for i in lp.UNSOLVED}
    segs = {i: x for i, x in segs.items() if len(x) > bu.MIN_RUNES}
    plain = np.array([r for w in e6.words(text=e6.body("pg1342.txt")) for r in w])
    print(f"python {sys.version.split()[0]}; segments {list(segs)}")
    bounds(segs=segs, plain=plain, rng=rng)
    summed_scan(segs=segs, plain=plain, rng=rng)
    skip_estimate(plain=plain, rng=rng)


if __name__ == "__main__":
    main()
