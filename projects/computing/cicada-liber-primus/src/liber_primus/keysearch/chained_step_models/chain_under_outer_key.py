"""Round #197: #181's chain controls planted again under an outer additive key that is redrawn at 19% of runes, scored
against #181's lines; reports how many each test still finds.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.chain_under_outer_key
"""

import sys
import time

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.chained_step_models import chained_nonzero_step as r179
from liber_primus.keysearch.chained_step_models import chained_nonzero_step_raw as r181
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96

RATE, SIGNS, M, HIT, MODE = 0.19, r179.SIGNS, r179.M, r179.HIT, r181.MODE


def outer(x: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """Add an outer key that holds its value and is redrawn at each rune with probability RATE."""
    change = np.r_[True, rng.random(len(x) - 1) < RATE]
    vals = rng.integers(lp.N, size=len(x))
    return (x + vals[np.maximum.accumulate(np.where(change, np.arange(len(x)), 0))]) % lp.N


def main() -> None:
    """Plant chain controls under an outer key and report how many each chain test finds."""
    rng = np.random.default_rng(197)
    t = time.time()
    segs = {i: np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i in r179.SEGS}
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
    short = [i for i in r179.SEGS if len(segs[i]) <= len(plain)]
    print(f"python {sys.version.split()[0]}; outer change rate {RATE}; segments {short}", flush=True)
    lines1 = {i: max(r181.test1(c=segs[i], rng=rng) for _ in range(r179.NULL1)) for i in short}
    found1, shares = 0, []
    words = [runes("DIVINITY"), runes("FIRFUMFERENFE")] + [
        list(rng.integers(0, M, size=int(rng.integers(5, 31)))) for _ in range(8)
    ]
    for word in words:
        i, cs, s = int(rng.choice(short)), int(rng.choice(SIGNS)), int(rng.choice(SIGNS))
        x = r179.chain(p=plain, k=np.array(word) % M, csign=cs, ksign=s, mode=MODE, rng=rng)[: len(segs[i])]
        c = outer(x=x, rng=rng)
        shares.append(float((c[1:] == c[:-1]).mean()))
        bare = float(r179.periodic(e=r179.stream(d=r179.steps(c=x, mode=MODE), sign=cs))[len(word) - 1])
        sc = float(r179.periodic(e=r179.stream(d=r179.steps(c=c, mode=MODE), sign=cs))[len(word) - 1])
        found1 += sc > lines1[i] and sc >= HIT
        print(f"   control 1 length {len(word)}, segment {i}: {sc:.3f} (bare {bare:.3f}), line {lines1[i]:.3f}")
    held = r96.streams()
    names = sorted(held)
    named = {n: np.asarray(s, dtype=np.int64) % M for n, s in keydiff.families().items()}
    picks = list(named) + [names[j] for j in rng.choice(len(names), size=9, replace=False)]
    found2 = 0
    for name in picks:
        k = named[name] if name in named else np.asarray(held[name], dtype=np.int64) % M
        i, cs, s, o = (
            int(rng.choice(short)),
            int(rng.choice(SIGNS)),
            int(rng.choice(SIGNS)),
            int(rng.integers(min(4096, len(k)))),
        )
        kt = np.resize(k, o + len(plain) + 1)[o:]
        x = r179.chain(p=plain, k=kt, csign=cs, ksign=s, mode=MODE, rng=rng)[: len(segs[i])]
        c = outer(x=x, rng=rng)
        shares.append(float((c[1:] == c[:-1]).mean()))
        line = max(r181.test2(c=segs[i], k=k, rng=rng)[0] for _ in range(r179.NULL2))
        bare = float(r179.slid(e=r179.stream(d=r179.steps(c=x, mode=MODE), sign=cs), k=k, ksign=s)[o + 1])
        v = r179.slid(e=r179.stream(d=r179.steps(c=c, mode=MODE), sign=cs), k=k, ksign=s)
        sc = float(v[o + 1])
        found2 += sc > line and sc >= HIT
        print(
            f"   control 2 {name}, offset {o}, segment {i}: {sc:.3f} (bare {bare:.3f}; best offset {v.max():.3f}), "
            f"line {line:.3f}; {time.time() - t:.0f} s",
            flush=True,
        )
    print(f"plants' doublet share: median {np.median(shares):.4f} (range {min(shares):.4f}-{max(shares):.4f})")
    print(f"test 1 finds {found1} of {len(words)}; test 2 finds {found2} of {len(picks)}")
    gate1, gate2 = found1 >= 0.8 * len(words), found2 >= 0.8 * len(picks)
    print(f"test 1 {'covered' if gate1 else 'open'}; test 2 {'covered' if gate2 else 'open'}; {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
