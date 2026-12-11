"""Round #181: #179's chained nonzero-step tests in raw mode only, with their own gates, over #179's keys and the
held-text streams mod 28; MOD28_PART 0/2 or 1/2 takes the named and solved keys with the first half of the held
streams by sorted name, or the rest.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.chained_nonzero_step_raw
"""

import os
import sys
import time

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.chained_step_models import chained_nonzero_step as r179
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96

MODE, SIGNS, M, HIT = "raw", r179.SIGNS, r179.M, r179.HIT


def keys(part: int) -> dict[str, np.ndarray]:
    """Return the keys of one part: the named keys and half of the held-text streams mod 28."""
    held = r96.streams()
    names = sorted(held)
    half = names[: len(names) // 2] if part == 0 else names[len(names) // 2 :]
    out = r179.keys() if part == 0 else {}
    return out | {name: np.asarray(held[name], dtype=np.int64) % M for name in half}


def test1(c: np.ndarray, *, rng: np.random.Generator | None) -> float:
    """Return the best column IoC of the raw step stream over periods, optionally permuted."""
    d = r179.steps(c=c, mode=MODE)
    if rng is not None:
        d = rng.permutation(d)
    return max(float(r179.periodic(e=r179.stream(d=d, sign=s)).max()) for s in SIGNS)


def test2(c: np.ndarray, *, k: np.ndarray, rng: np.random.Generator | None) -> tuple[float, str]:
    """Return the best score of the raw steps with a named key subtracted, optionally permuted."""
    d = r179.steps(c=c, mode=MODE)
    if rng is not None:
        d = rng.permutation(d)
    best, where = 0.0, ""
    for s in SIGNS:
        e = r179.stream(d=d, sign=s)
        for ks in SIGNS:
            v = r179.slid(e=e, k=k, ksign=ks)
            o = int(v.argmax())
            if v[o] > best:
                best, where = float(v[o]), f"chain {s:+d}, key {ks:+d}, offset {o}"
    return best, where


def main() -> None:
    """Run the plant gates, then both raw chain tests on the segments and permuted copies."""
    part = int(os.environ["MOD28_PART"].split("/")[0])
    rng = np.random.default_rng((181, part))
    segs = {i: np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i in r179.SEGS}
    ks = keys(part=part)
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
    print(f"python {sys.version.split()[0]}; part {part}/2; segments {r179.SEGS}; keys {len(ks)}", flush=True)
    t = time.time()
    lines1 = {i: max(test1(c=c, rng=rng) for _ in range(r179.NULL1)) for i, c in segs.items()}
    real1 = {i: test1(c=c, rng=None) for i, c in segs.items()}
    for i in segs:
        print(f"test 1 segment {i}: real {real1[i]:.3f}, line {lines1[i]:.3f}")
    lines2, real2 = {}, {}
    for i, c in segs.items():
        for name, k in ks.items():
            lines2[i, name] = max(test2(c=c, k=k, rng=rng)[0] for _ in range(r179.NULL2))
            real2[i, name] = test2(c=c, k=k, rng=None)
        top = max(ks, key=lambda n: real2[i, n][0] - lines2[i, n])
        print(
            f"test 2 segment {i}: best margin {top}: real {real2[i, top][0]:.3f} ({real2[i, top][1]}), "
            f"line {lines2[i, top]:.3f}; {time.time() - t:.0f} s",
            flush=True,
        )
    short = [i for i in r179.SEGS if len(segs[i]) <= len(plain)]
    found1 = 0
    words = [runes("DIVINITY"), runes("FIRFUMFERENFE")] + [
        list(rng.integers(0, M, size=int(rng.integers(5, 31)))) for _ in range(8)
    ]
    for word in words:
        i, cs, s = int(rng.choice(short)), int(rng.choice(SIGNS)), int(rng.choice(SIGNS))
        c = r179.chain(p=plain, k=np.array(word) % M, csign=cs, ksign=s, mode=MODE, rng=rng)[: len(segs[i])]
        sc = float(r179.periodic(e=r179.stream(d=r179.steps(c=c, mode=MODE), sign=cs))[len(word) - 1])
        found1 += sc > lines1[i] and sc >= HIT
        print(f"   control 1 {lp.latin(word)} (length {len(word)}), segment {i} length: {sc:.3f}, line {lines1[i]:.3f}")
    held = [n for n in ks if " :: " in n]
    picks = list(keydiff.families()) + [held[j] for j in rng.choice(len(held), size=9, replace=False)]
    found2 = 0
    for name in picks:
        k = ks[name] if name in ks else np.asarray(r179.keys()[name], dtype=np.int64)
        i, cs, s, o = (
            int(rng.choice(short)),
            int(rng.choice(SIGNS)),
            int(rng.choice(SIGNS)),
            int(rng.integers(min(4096, len(k)))),
        )
        # slid() tiles a key shorter than offset plus length, so the plant reads the same tiled key
        kt = np.resize(k, o + len(plain) + 1)[o:]
        c = r179.chain(p=plain, k=kt, csign=cs, ksign=s, mode=MODE, rng=rng)[: len(segs[i])]
        line = lines2.get((i, name))
        if line is None:
            line = max(test2(c=segs[i], k=k, rng=rng)[0] for _ in range(r179.NULL2))
        sc = float(r179.slid(e=r179.stream(d=r179.steps(c=c, mode=MODE), sign=cs), k=k, ksign=s)[o + 1])
        found2 += sc > line and sc >= HIT
        print(f"   control 2 {name}, offset {o}, segment {i} length: {sc:.3f}, line {line:.3f}")
    gate1, gate2 = found1 >= 0.8 * len(words), found2 >= 0.8 * len(picks)
    print(f"power gate test 1: {found1} of {len(words)}, {'passed' if gate1 else 'void'}")
    print(f"power gate test 2: {found2} of {len(picks)}, {'passed' if gate2 else 'void'}")
    hits = [f"test 1 segment {i}" for i in segs if gate1 and real1[i] > lines1[i] and real1[i] >= HIT]
    hits += [f"test 2 segment {i} {n}" for (i, n), (v, _) in real2.items() if gate2 and v > lines2[i, n] and v >= HIT]
    print(f"hits: {hits or 'none'}; finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
