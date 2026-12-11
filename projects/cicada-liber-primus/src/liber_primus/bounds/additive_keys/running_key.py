"""Running-key test: if the unsolved pages use English rune text as key (c = p + k or p - k), the lag-1 differences
convolve two English difference distributions. Compare that shape, with and without doublet avoidance, against the
unsolved pages' non-zero differences, as doublet_avoidance.py does for numeric keys.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.additive_keys.running_key
"""

import random
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.core.doublet_avoidance import diffs

N = 29
REPEATS = 40
RNG = random.Random(4085)


def encipher(plain, *, key, sign, rule, rate):
    """Encipher a rune stream with a running key, re-keying on a doublet according to the avoidance rule."""
    out, ki = [], 0
    for p in plain:
        c = (p + sign * key[ki]) % N
        ki += 1
        if out and c == out[-1] and RNG.random() < rate:
            if rule == "skip key":
                while c == out[-1]:
                    c = (p + sign * key[ki]) % N
                    ki += 1
            elif rule == "redraw":
                c = RNG.choice([x for x in range(N) if x != out[-1]])
        out.append(c)
    return out


def main():
    """Compare simulated running-key difference shapes with the unsolved pages non-zero differences."""
    segs = lp.segments()
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    corpus = [r for s in plain for r in s]
    obs = diffs([[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED])
    share, nz = obs[0] / obs.sum(), obs[1:]
    print(
        f"python {sys.version.split()[0]}; unsolved pairs {int(obs.sum())}, doublet share {share:.4f}; key corpus "
        f"{len(corpus)} runes of solved plaintext; repeats {REPEATS}"
    )
    print(
        "sign, rule: simulated doublet share; chi-square of simulated non-zero shape vs observed (df 27, 5% about 39.1)"
    )

    def run(s, sign, rule, rate):
        streams = []
        for p in plain:
            for _ in range(REPEATS):
                off = RNG.randrange(len(corpus))
                key = (corpus[off:] + corpus[:off]) * 3
                streams.append(encipher(plain=p, key=key, sign=sign, rule=rule, rate=rate))
        return diffs(streams)

    u = np.bincount(np.asarray(corpus), minlength=N) / len(corpus)
    obs_ioc = lp.ioc([r for i in lp.UNSOLVED for w in segs[i][0] for r in w])
    rand = [lp.ioc([RNG.randrange(N) for _ in range(int(obs.sum()) + 9)]) for _ in range(2000)]
    print(
        f"unigram IoC (x 29): observed {obs_ioc:.4f}; uniform-key null mean {np.mean(rand):.4f}, sd {np.std(rand):.4f}"
    )
    for sign, label in ((1, "c = p + k"), (-1, "c = p - k")):
        conv = np.array([sum(u[a] * u[(sign * (c - a)) % N] for a in range(N)) for c in range(N)])
        print(
            f"  running key {label}: predicted IoC {float((conv**2).sum() * N):.4f}, "
            f"z {(float((conv**2).sum() * N) - np.mean(rand)) / np.std(rand):+.1f}"
        )
    for sign, label in ((1, "c = p + k"), (-1, "c = p - k")):
        base = run(None, sign, "none", 0)
        rate = max(1 - share / (base[0] / base.sum()), 0)
        for rule in ("none", "skip key", "redraw"):
            sim = base if rule == "none" else run(None, sign, rule, rate)
            exp = sim[1:] / sim[1:].sum() * nz.sum()
            print(
                f"  {label} {rule:9s}: doublet {sim[0] / sim.sum():.4f}; chi-square {float(np.sum((nz - exp) ** 2 / exp)):7.1f}"
            )


if __name__ == "__main__":
    sys.exit(main())
