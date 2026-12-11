"""Round #179: the chained nonzero-step model, c_i = c_(i-1) ± (1 + ((p_i ± k_i) mod 28)), via its step stream e. Test
1 is the column IoC of e at periods 1–30 against 200 permutations; test 2 subtracts the named streams and the solved
text at offsets 0–4,095 against 20 permutations per key. Both are gated on planted chains.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.chained_nonzero_step
"""

import sys
import time

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp

M, PERIODS, OFFSETS, NULL1, NULL2, HIT = 28, range(1, 31), 4096, 200, 20, 1.3
MODES, SIGNS = ("raw", "F in clear"), (1, -1)
SEGS = [i for i in lp.UNSOLVED if sum(map(len, lp.segments()[i][0])) >= 200]


def steps(c: np.ndarray, mode: str) -> np.ndarray:
    """Return a segment's nonzero differences d (doublets dropped), with clear F's removed first in that mode."""
    if mode == "F in clear":
        c = c[c != lp.F]
    d = np.diff(c) % lp.N
    return d[d != 0]


def stream(d: np.ndarray, sign: int) -> np.ndarray:
    """Return the step stream e = (sign * d - 1) mod 28 of a difference sequence."""
    return ((sign * d) % lp.N - 1) % M


def ioc28(x: np.ndarray) -> float:
    """Return the index of coincidence of a sequence over 28 symbols."""
    n = np.bincount(x, minlength=M)
    t = n.sum()
    return float((n * (n - 1)).sum() / (t * (t - 1)) * M)


def periodic(e: np.ndarray) -> np.ndarray:
    """Return the mean column IoC × 28 at each period."""
    return np.array([np.mean([ioc28(x=e[j::p]) for j in range(p)]) for p in PERIODS])


def slid(e: np.ndarray, *, k: np.ndarray, ksign: int) -> np.ndarray:
    """Return the IoC × 28 of e − ksign·k at every offset, the key tiled when it is shorter than offset plus length."""
    n = len(e)
    offs = min(OFFSETS, len(k))
    kk = np.resize(k, offs + n).astype(np.int16)
    win = np.lib.stride_tricks.sliding_window_view(kk, n)[:offs]
    x = (e[None, :].astype(np.int16) - ksign * win) % M
    cnt = np.bincount((x + M * np.arange(offs, dtype=np.int16)[:, None].astype(np.int64)).ravel(), minlength=offs * M)
    cnt = cnt.reshape(offs, M).astype(np.float64)
    return (cnt * (cnt - 1)).sum(axis=1) / (n * (n - 1)) * M


def keys() -> dict[str, np.ndarray]:
    """Return the named and solved-text key streams mod 28."""
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
    pv = np.array(lp.primes(lp.N), dtype=np.int64)
    out = {name: np.asarray(s, dtype=np.int64) % M for name, s in keydiff.families().items()}
    out["solved text, indices"] = plain % M
    out["solved text, prime values"] = pv[plain] % M
    return out


def chain(p: np.ndarray, k: np.ndarray, csign: int, ksign: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Encipher p by the chain; in F-in-clear mode a plaintext F is written as F, holding the chain and the key."""
    out, prev, j = [], int(rng.integers(1, lp.N)), 0
    for r in p:
        if mode == "F in clear" and r == lp.F:
            out.append(lp.F)
            continue
        prev = (prev + csign * (1 + (int(r) + ksign * int(k[j % len(k)])) % M)) % lp.N
        out.append(prev)
        j += 1
    return np.array(out, dtype=np.int64)


def test1(c: np.ndarray, *, rng: np.random.Generator | None) -> float:
    """Return the maximum periodic score over period, chain sign and mode, on c or (with rng) a permutation of d."""
    best = 0.0
    for mode in MODES:
        d = steps(c=c, mode=mode)
        if rng is not None:
            d = rng.permutation(d)
        for s in SIGNS:
            best = max(best, float(periodic(e=stream(d=d, sign=s)).max()))
    return best


def test2(c: np.ndarray, *, k: np.ndarray, rng: np.random.Generator | None) -> tuple[float, str]:
    """Return the best score of the steps with a named key subtracted over modes and offsets."""
    best, where = 0.0, ""
    for mode in MODES:
        d = steps(c=c, mode=mode)
        if rng is not None:
            d = rng.permutation(d)
        for s in SIGNS:
            e = stream(d=d, sign=s)
            for ks in SIGNS:
                v = slid(e=e, k=k, ksign=ks)
                o = int(v.argmax())
                if v[o] > best:
                    best, where = float(v[o]), f"{mode}, chain {s:+d}, key {ks:+d}, offset {o}"
    return best, where


def main() -> None:
    """Run the plant gates, then both chain tests on the segments and permuted copies."""
    rng = np.random.default_rng(179)
    segs = {i: np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i in SEGS}
    ks = keys()
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
    print(f"python {sys.version.split()[0]}; segments {SEGS}; keys {len(ks)}; solved text {len(plain)} runes")
    t = time.time()
    test2(c=segs[15], k=ks["primes"], rng=rng)
    print(f"one unit (segment 15, one key, eight settings): {time.time() - t:.2f} s")

    lines1, real1 = {}, {}
    for i, c in segs.items():
        lines1[i] = max(test1(c=c, rng=rng) for _ in range(NULL1))
        real1[i] = test1(c=c, rng=None)
        print(f"test 1 segment {i}: real {real1[i]:.3f}, line {lines1[i]:.3f}")
    lines2, real2 = {}, {}
    for i, c in segs.items():
        for name, k in ks.items():
            lines2[i, name] = max(test2(c=c, k=k, rng=rng)[0] for _ in range(NULL2))
            real2[i, name] = test2(c=c, k=k, rng=None)
        top = max(ks, key=lambda n: real2[i, n][0] - lines2[i, n])
        print(
            f"test 2 segment {i}: best margin {top}: real {real2[i, top][0]:.3f} ({real2[i, top][1]}), "
            f"line {lines2[i, top]:.3f}"
        )
        for name in ks:
            if real2[i, name][0] > lines2[i, name]:
                print(f"   above line: {name} {real2[i, name][0]:.3f} > {lines2[i, name]:.3f} ({real2[i, name][1]})")

    short = [i for i in SEGS if len(segs[i]) <= len(plain)]
    found1, n1 = 0, 0
    for kw in ["DIVINITY", "FIRFUMFERENFE"] + [None] * 3:
        word = runes(kw) if kw else list(rng.integers(0, M, size=int(rng.integers(5, 31))))
        for mode in MODES:
            i = int(rng.choice(short))
            cs, s = int(rng.choice(SIGNS)), int(rng.choice(SIGNS))
            c = chain(p=plain, k=np.array(word) % M, csign=cs, ksign=s, mode=mode, rng=rng)[: len(segs[i])]
            e = stream(d=steps(c=c, mode=mode), sign=cs)
            sc = float(periodic(e=e)[len(word) - 1])
            found1 += sc > lines1[i] and sc >= HIT
            n1 += 1
            print(
                f"   control 1 {kw or 'random'} (length {len(word)}), {mode}, segment {i} length: "
                f"{sc:.3f} at its period, line {lines1[i]:.3f}"
            )
    found2, n2 = 0, 0
    for name in keydiff.families():
        for mode in MODES:
            i = int(rng.choice(short))
            cs, s, o = int(rng.choice(SIGNS)), int(rng.choice(SIGNS)), int(rng.integers(OFFSETS))
            k = ks[name]
            c = chain(p=plain, k=k[o:], csign=cs, ksign=s, mode=mode, rng=rng)[: len(segs[i])]
            # The first difference is the second rune's step, so the planted key at o lines up at o + 1.
            sc = float(slid(e=stream(d=steps(c=c, mode=mode), sign=cs), k=k, ksign=s)[o + 1])
            found2 += sc > lines2[i, name] and sc >= HIT
            n2 += 1
            print(f"   control 2 {name}, {mode}, offset {o}, segment {i} length: {sc:.3f}, line {lines2[i, name]:.3f}")
    gate1, gate2 = found1 >= 0.8 * n1, found2 >= 0.8 * n2
    print(f"power gate test 1: {found1} of {n1}, {'passed' if gate1 else 'void'}")
    print(f"power gate test 2: {found2} of {n2}, {'passed' if gate2 else 'void'}")
    hits = [f"test 1 segment {i}" for i in SEGS if gate1 and real1[i] > lines1[i] and real1[i] >= HIT]
    hits += [f"test 2 segment {i} {n}" for (i, n), (v, _) in real2.items() if gate2 and v > lines2[i, n] and v >= HIT]
    print(f"hits: {hits or 'none'}; finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
