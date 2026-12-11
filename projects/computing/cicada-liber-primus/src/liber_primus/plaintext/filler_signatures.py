"""Round #185: signatures of hand-made or naive filler (+-1 steps, lag-2 alternation, repeat avoidance at lags 2-5,
under-dispersed block counts, direction changes) on each unsolved segment and the whole stream, against 1,000
simulations with 81% of doublets redrawn; three decoy generators plant the controls.
Usage: lab.py run cicada-liber-primus liber_primus.plaintext.filler_signatures
"""

import sys
import time

import numpy as np

from liber_primus.core import gematria as lp

SIMS, SKIP, Z, BLOCK, PLANTS, GATE = 1_000, 0.81, 3.69, 290, 10, 8
STATS = ("±1 steps", "alternation", "repeat at lags 2-5", "block chi-square", "direction changes")


def stats(c: np.ndarray, freq: np.ndarray) -> np.ndarray:
    """Return the five statistics for each row of a (m, n) rune array."""
    d = (c[:, 1:] - c[:, :-1]) % lp.N
    rep = np.zeros(c[:, 5:].shape, dtype=bool)
    for lag in range(2, 6):
        rep |= c[:, 5:] == c[:, 5 - lag : -lag]
    nb = c.shape[1] // BLOCK
    blocks = c[:, : nb * BLOCK].reshape(len(c), nb, BLOCK)
    counts = (blocks[..., None] == np.arange(lp.N)).sum(axis=2)
    exp = BLOCK * freq
    s = np.sign(np.diff(c, axis=1))
    turns = np.array([(np.diff(r[r != 0]) != 0).mean() for r in s])
    return np.stack(
        [
            np.isin(d, (1, lp.N - 1)).mean(axis=1),
            (c[:, 2:] == c[:, :-2]).mean(axis=1),
            rep.mean(axis=1),
            ((counts - exp) ** 2 / exp).sum(axis=(1, 2)),
            turns,
        ],
        axis=1,
    )


def simulate(m: int, *, n: int, freq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return m random streams of length n from the frequencies with 81% of doublets redrawn."""
    c = rng.choice(lp.N, size=(m, n), p=freq)
    avoid = rng.random(size=(m, n)) < SKIP
    while True:
        bad = np.zeros((m, n), dtype=bool)
        bad[:, 1:] = (c[:, 1:] == c[:, :-1]) & avoid[:, 1:]
        if not bad.any():
            return c
        c[bad] = rng.choice(lp.N, size=int(bad.sum()), p=freq)


def skip_rule(draw, *, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return n draws, discarding repeats with the skip probability."""
    out = [draw(None)]
    while len(out) < n:
        x = draw(out)
        if x == out[-1] and rng.random() < SKIP:
            continue
        out.append(x)
    return np.array(out)


def hand(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a hand-made-style stream avoiding recent runes and stepping by one."""

    def draw(prev: list[int] | None) -> int:
        while True:
            x = int(rng.integers(lp.N))
            if prev and rng.random() < 0.5 and x in prev[-3:]:
                continue
            return (prev[-1] + int(rng.choice((-1, 1)))) % lp.N if prev and rng.random() < 2 / lp.N else x

    return skip_rule(draw=draw, n=n, rng=rng)


def balanced(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a stream dealt from reshuffled full decks of the alphabet."""
    deck: list[int] = []

    def draw(prev: list[int] | None) -> int:
        if not deck:
            deck.extend(rng.permutation(lp.N).tolist())
        return deck.pop()

    return skip_rule(draw=draw, n=n, rng=rng)


def lcg(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a stream from a linear congruential generator mod 29."""
    state = [int(rng.integers(2**31))]

    def draw(prev: list[int] | None) -> int:
        state[0] = (1103515245 * state[0] + 12345) & 0x7FFFFFFF
        return state[0] % lp.N

    return skip_rule(draw=draw, n=n, rng=rng)


def zscores(c: np.ndarray, *, freq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return each statistic's z-score against simulated streams of the same frequencies."""
    nl = stats(c=simulate(m=SIMS, n=len(c), freq=freq, rng=rng), freq=freq)
    return (stats(c=c[None, :], freq=freq)[0] - nl.mean(axis=0)) / nl.std(axis=0)


def main() -> None:
    """Score every segment and the whole stream, then check the decoy controls."""
    rng = np.random.default_rng(185)
    t = time.time()
    segs = lp.segments()
    units = {f"segment {i}": np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED}
    units = {k: v for k, v in units.items() if len(v) >= 200}
    lengths = [len(v) for v in units.values()]
    units["whole stream"] = np.concatenate(list(units.values()))
    freq = np.bincount(units["whole stream"], minlength=lp.N) / len(units["whole stream"])
    print(f"python {sys.version.split()[0]}; units {[(k, len(v)) for k, v in units.items()]}; statistics {STATS}")
    hits = []
    for name, c in units.items():
        z = zscores(c=c, freq=freq, rng=rng)
        flag = bool((np.abs(z) >= Z).any())
        print(f"   {name}: z {np.round(z, 2).tolist()}{' HIT' if flag else ''}; {time.time() - t:.0f} s", flush=True)
        if flag:
            hits.append(name)
    gate = True
    for label, gen in (("hand-like", hand), ("balanced decks", balanced), ("glibc LCG", lcg)):
        found = 0
        for _ in range(PLANTS):
            c = gen(n=int(rng.choice(lengths)), rng=rng)
            z = zscores(c=c, freq=freq, rng=rng)
            found += bool((np.abs(z) >= Z).any())
        print(f"   control {label}: found {found} of {PLANTS}; last z {np.round(z, 2).tolist()}", flush=True)
        gate &= found >= GATE
    print(f"power gate: {'passed' if gate else 'void'}")
    print(f"hits: {(hits if gate else 'gate failed') or 'none'}; finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
