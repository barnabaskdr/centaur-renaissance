"""Round #257: each unsolved segment forward move-to-front coded from the Gematria order; column IoC of the ranks at
periods 1-30 against shuffles, and the nine named streams searched on the rank heads with the key skipping at rank
0, beside permuted heads, with planted controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.move_to_front_ranks
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.key_difference import families
from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM

PRE, TOP, SPAN, PERIODS, SHUFFLES, RATE = 30, 8, 65_536, range(1, 31), 200, 0.81
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
STREAMS = {name: np.array(v, dtype=np.int64) % lp.N for name, v in families().items()}


def mtf_forward(c: list[int]) -> list[int]:
    """Return the move-to-front ranks of the runes, starting from the Gematria order."""
    order, out = list(range(lp.N)), []
    for r in c:
        j = order.index(r)
        out.append(j)
        order.insert(0, order.pop(j))
    return out


def mtf_inverse(x: list[int]) -> list[int]:
    """Return the runes whose move-to-front ranks are given."""
    order, out = list(range(lp.N)), []
    for j in x:
        r = order.pop(j)
        out.append(r)
        order.insert(0, r)
    return out


def encode(plain: list[int], *, k: np.ndarray, off: int, rng: np.random.Generator) -> list[int]:
    """Return ranks x = p + k with the key skipped where x would be 0, at the skip rate."""
    out, j = [], off
    for p in plain:
        x = (p + int(k[j % len(k)])) % lp.N
        j += 1
        if x == 0 and rng.random() < RATE:
            x = (p + int(k[j % len(k)])) % lp.N
            j += 1
        out.append(x)
    return out


def decrypt(x: list[int], *, k: np.ndarray, off: int, sign: int, model: lp.NGram) -> tuple[float, list[int]]:
    """Return the best score and plaintext of a width-limited beam that skips the key at rank 0."""
    beams = [(0.0, off, ())]
    for xi in x:
        nxt = []
        for sc, j, p in beams:
            opts = [((xi - sign * int(k[j % len(k)])) % lp.N, j + 1)]
            if xi:
                q = (xi - sign * int(k[(j + 1) % len(k)])) % lp.N
                if (q + sign * int(k[j % len(k)])) % lp.N == 0:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    sc, _, p = beams[0]
    return sc / len(x), list(p)


def search(x: list[int], k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Prefilter offsets and both signs, then beam-decrypt the top candidates."""
    win = np.lib.stride_tricks.sliding_window_view(k, PRE)[: min(SPAN, len(k) - PRE)]
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(x[:PRE])[None, :] - sign * win) % lp.N)
        for off in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(x=x, k=k, off=int(off), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def ioc(x: np.ndarray, period: int) -> float:
    """Return the mean column IoC of the ranks at one period."""
    num = den = 0.0
    for col in range(period):
        n = np.bincount(x[col::period], minlength=lp.N)
        num += float((n * (n - 1)).sum())
        den += float(n.sum() * (n.sum() - 1))
    return lp.N * num / den


def best_ioc(x: np.ndarray) -> tuple[float, int]:
    """Return the highest column IoC over the periods, and that period."""
    vals = [ioc(x=x, period=p) for p in PERIODS]
    j = int(np.argmax(vals))
    return vals[j], PERIODS[j]


def _work(item: tuple[int, list[int], list[int], str]) -> tuple:
    i, x, xn, stream = item
    real, desc = search(x=x, k=STREAMS[stream], model=d2.MODEL)
    null, _ = search(x=xn, k=STREAMS[stream], model=d2.MODEL)
    return real, null, stream, i, desc


def main() -> None:
    """Check the rank counts, calibrate the shuffle line, then search the streams and controls."""
    rng = np.random.default_rng(257)
    segs = {i: [r for w in lp.segments()[i][0] for r in w] for i in lp.UNSOLVED}
    ranks = {i: mtf_forward(c=c) for i, c in segs.items()}
    zeros = sum(x.count(0) for x in ranks.values())
    doublets = sum(sum(a == b for a, b in itertools.pairwise(c)) for c in segs.values())
    print(f"python {sys.version.split()[0]}; rank 0 {zeros}, doublets {doublets}; check {zeros - 9 <= doublets}")
    long = {i: np.array(x) for i, x in ranks.items() if len(x) >= d2.HEAD}
    real = max(((*best_ioc(x=x), i) for i, x in long.items()), key=lambda t: t[0])
    null = [max(best_ioc(x=rng.permutation(x))[0] for x in long.values()) for _ in range(SHUFFLES)]
    line = float(np.quantile(null, 0.99))
    plant = encode(plain=PLAIN[3], k=np.array(runes("DIVINITY")), off=0, rng=rng)
    print(f"   round trip exact: {mtf_forward(c=mtf_inverse(x=plant)) == plant}")
    pv = ioc(x=np.array(plant), period=8)
    print(f"control IoC at period 8 (DIVINITY, segment 4): {pv:.3f}; line {line:.3f}; passes {pv > line}")
    print(
        f"#257 rank-stream IoC: real max {real[0]:.3f} (segment {real[2]}, period {real[1]}); family-wise line "
        f"{line:.3f}; hit {real[0] > line}",
        flush=True,
    )
    k = STREAMS["phi(primes)"]
    ctrl = search(x=encode(plain=PLAIN[3][: d2.HEAD], k=k, off=0, rng=rng), k=k, model=HELD)[0]
    jobs = []
    for i, x in ranks.items():
        if len(x) >= d2.HEAD:
            head = x[: d2.HEAD]
            perm = [int(v) for v in rng.permutation(head)]
            jobs += [(i, head, perm, s) for s in STREAMS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, jobs, chunksize=4))
    k1.report(label=f"#257 move-to-front ranks, named streams ({len(jobs)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
