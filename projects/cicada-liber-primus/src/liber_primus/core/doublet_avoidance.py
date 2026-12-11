"""If the unsolved pages' doublet deficit comes from an encipherer avoiding doublets, where did the removed doublets
go? Simulate c = p + k on the solved plaintext under avoidance rules, thin each to the observed doublet share, and
compare its non-zero lag-1 difference distribution with the unsolved pages'.
Usage: lab.py run cicada-liber-primus liber_primus.core.doublet_avoidance
"""

import random
import sys
from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp

N = 29
REPEATS = 80
RNG = random.Random(4084)


def diffs(streams):
    """Return the counts of lag-1 differences mod 29 across rune streams."""
    c = Counter((s[j] - s[j - 1]) % N for s in streams for j in range(1, len(s)))
    return np.array([c[k] for k in range(N)], dtype=float)


def keys(kind, length):
    """Return a random, totient-prime or prime key stream of the given length."""
    if kind == "uniform random":
        return [RNG.randrange(N) for _ in range(length)]
    off = RNG.randrange(5000)
    if kind == "totient primes":
        return lp.key_stream(cipher_len=length, kind="totient", offset=off)
    if kind == "primes":
        return lp.primes(length + off + 1)[off:]
    raise ValueError(kind)


def encipher(plain, *, key, rule, rate):
    """Encipher a plaintext additively, re-keying a doublet with the given probability under a rule."""
    out, ki = [], 0
    for p in plain:
        c = (p + key[ki]) % N
        ki += 1
        if out and c == out[-1] and RNG.random() < rate:
            if rule == "shift +1":
                c = (c + 1) % N
            elif rule == "shift +-1":
                c = (c + RNG.choice((1, -1))) % N
            elif rule == "skip key":
                while c == out[-1]:
                    c = (p + key[ki]) % N
                    ki += 1
            elif rule == "redraw":
                c = RNG.choice([x for x in range(N) if x != out[-1]])
        out.append(c)
    return out


def main():
    """Compare simulated non-zero difference distributions under each avoidance rule with the pages."""
    segs = lp.segments()
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    obs = diffs([[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED])
    share = obs[0] / obs.sum()
    nz = obs[1:]
    print(
        f"python {sys.version.split()[0]}; unsolved pairs {int(obs.sum())}, doublet share {share:.4f}; repeats {REPEATS}"
    )
    z = (nz - nz.mean()) / np.sqrt(nz.mean())
    print(
        f"observed non-zero bins: max z {z.max():+.1f} at d={int(z.argmax()) + 1}, min z {z.min():+.1f} at "
        f"d={int(z.argmin()) + 1}; d=1 {int(nz[0])}, d=28 {int(nz[-1])}, mean {nz.mean():.1f}"
    )
    print(
        f"chi-square of uniform non-zero prediction {float(np.sum((nz - nz.mean()) ** 2 / nz.mean())):.1f} "
        f"(df 27, 5% about {27 + 1.645 * np.sqrt(54):.1f})"
    )
    print("key family, rule: simulated doublet share; chi-square of simulated non-zero shape vs observed (df 27)")
    for kind in ("uniform random", "totient primes", "primes"):
        base = diffs(
            [
                encipher(plain=s, key=keys(kind=kind, length=3 * len(s)), rule="none", rate=0)
                for s in plain
                for _ in range(REPEATS)
            ]
        )
        rate = 1 - share / (base[0] / base.sum())
        for rule in ("none", "shift +1", "shift +-1", "skip key", "redraw"):
            sim = diffs(
                [
                    encipher(plain=s, key=keys(kind=kind, length=3 * len(s)), rule=rule, rate=max(rate, 0))
                    for s in plain
                    for _ in range(REPEATS)
                ]
            )
            exp = sim[1:] / sim[1:].sum() * nz.sum()
            chi = float(np.sum((nz - exp) ** 2 / exp))
            print(f"  {kind:15s} {rule:10s}: doublet {sim[0] / sim.sum():.4f}; chi-square {chi:7.1f}")


if __name__ == "__main__":
    sys.exit(main())
