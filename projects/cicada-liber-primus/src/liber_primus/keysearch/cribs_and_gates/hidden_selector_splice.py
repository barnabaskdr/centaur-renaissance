"""Round #243: two named streams on one position counter, spliced by a hidden selector; the skip rule applies within a
run of one stream, and doublets are allowed only at switches. A beam over (selector, counter) on the 200-rune heads
beside permuted copies, with five planted controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.cribs_and_gates.hidden_selector_splice
"""

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, pairwise

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

OFFSETS, BEAM, RUN, PLANTS, GATE = 256, 8, 8, 5, 4
STAY, SWITCH = math.log(1 - 1 / RUN), math.log(1 / RUN)
STREAMS = {n: [int(x) % lp.N for x in s] for n, s in keydiff.families().items()}
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def decrypt(c: list[int], *, ka: list[int], kb: list[int], off: int, sign: int, model: lp.NGram) -> tuple[float, tuple]:
    """Decrypt by beam over the selector and the counter, doublets allowed only at switches."""
    ks = (ka, kb)
    beams = [(0.0, 0.0, s, off, ()) for s in (0, 1)]
    for i, ci in enumerate(c):
        nxt = {}
        for rank, sc, s, j, p in beams:
            opts = [(s, j, STAY)] if i == 0 else [(s, j, STAY), (1 - s, j, SWITCH)]
            for s2, j2, cost in opts:
                if i and ci == c[i - 1] and s2 == s:
                    continue
                steps = [(j2, (ci - sign * ks[s2][j2]) % lp.N)]
                if i and s2 == s and ci != c[i - 1]:
                    q = (ci - sign * ks[s2][j2 + 1]) % lp.N
                    if (q + sign * ks[s2][j2]) % lp.N == c[i - 1]:
                        steps.append((j2 + 1, q))
                for jj, r in steps:
                    inc = float(model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r])
                    key = (s2, jj + 1, (*p[-2:], r))
                    cand = (rank + inc + cost, sc + inc, s2, jj + 1, (*p, r))
                    if key not in nxt or cand[0] > nxt[key][0]:
                        nxt[key] = cand
        beams = sorted(nxt.values(), key=lambda b: -b[0])[:BEAM]
    best = max(beams, key=lambda b: b[1])
    return best[1] / len(c), best[4]


def search(c: list[int], ka: list[int], kb: list[int], model: lp.NGram) -> tuple[float, str]:
    """Return the best beam score and decrypt over all offsets and signs for a stream pair."""
    best = (-99.0, "")
    for off in range(OFFSETS):
        for sign in (1, -1):
            sc, p = decrypt(c=c, ka=ka, kb=kb, off=off, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {off} :: {lp.latin(p[:30])}")
    return best


def encipher(plain: list[int], *, ka: list[int], kb: list[int], off: int, rng: np.random.Generator) -> list[int]:
    """Encipher with a hidden selector switching between two streams on one counter."""
    ks, s, j, out = (ka, kb), int(rng.integers(2)), off, []
    for i, pr in enumerate(plain):
        switched = i > 0 and rng.random() < 1 / RUN
        s = 1 - s if switched else s
        c = (pr + ks[s][j]) % lp.N
        if out and not switched and c == out[-1] and rng.random() < 0.81:
            j += 1
            c = (pr + ks[s][j]) % lp.N
        j += 1
        out.append(c)
    return out


def _work(pair: tuple[str, str]) -> list[tuple]:
    a, b = pair
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = search(c=c, ka=STREAMS[a], kb=STREAMS[b], model=d2.MODEL)
        null, _ = search(c=cn, ka=STREAMS[a], kb=STREAMS[b], model=d2.MODEL)
        rows.append((real, null, f"{a} + {b}", i, desc))
    return rows


def main() -> None:
    """Run the planted controls, then every stream pair on the heads and permuted copies."""
    rng = np.random.default_rng(243)
    pairs = list(combinations(sorted(STREAMS), 2))
    print(f"python {sys.version.split()[0]}; pairs {len(pairs)}; offsets {OFFSETS}; beam {BEAM}", flush=True)
    found = 0
    for _ in range(PLANTS):
        a, b = pairs[int(rng.integers(len(pairs)))]
        off = int(rng.integers(OFFSETS))
        c = encipher(plain=PLAIN[3][: d2.HEAD], ka=STREAMS[a], kb=STREAMS[b], off=off, rng=rng)
        sc = decrypt(c=c, ka=STREAMS[a], kb=STREAMS[b], off=off, sign=1, model=HELD)[0]
        found += sc >= k1.HIT
        print(
            f"   control {a} + {b} offset {off}: {sc:.3f}; doublets {sum(x == y for x, y in pairwise(c))}",
            flush=True,
        )
    passed = found >= GATE
    print(f"controls reaching the line: {found} of {PLANTS}; control passes {passed}", flush=True)
    # SPLICE_PART i/n runs every nth pair from i, for parts under 30 minutes
    i, n = map(int, os.environ.get("SPLICE_PART", "0/1").split("/"))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, pairs[i::n]) for r in rs]
    k1.report(
        label=f"#243 spliced named streams, part {i}/{n} ({len(rows)} searches)",
        rows=rows,
        ctrl=k1.HIT if passed else -99.0,
    )


if __name__ == "__main__":
    main()
