"""Round #419: a self-decimated prime stream, the index moving by 1 + (clock mod m), m 2-29, with the clock phi(p), p
or n at the index and the output phi(p) or p. Each start below 5,000 is its own walk; #304's prefilter and skip
beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.self_decimated_prime_stream
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

STEPS, SIZE = d2.HEAD + 60, OFFSETS + (d2.HEAD + 60) * 30
P = np.array(lp.primes(SIZE), dtype=np.int64)
CLOCKS = {"phi(p)": P - 1, "p": P, "n": np.arange(1, SIZE + 1)}
OUTPUTS = {"phi(p)": (P - 1) % lp.N, "p": P % lp.N}


def walk(clock: str, m: int, out: str) -> np.ndarray:
    """Return the output stream along every start index of a self-decimated walk."""
    idx = np.zeros((OFFSETS, STEPS), dtype=np.int64)
    idx[:, 0] = np.arange(OFFSETS)
    for t in range(1, STEPS):
        idx[:, t] = idx[:, t - 1] + 1 + CLOCKS[clock][idx[:, t - 1]] % m
    return OUTPUTS[out][idx]


def search(c: list[int], keys: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Score each walk by prefilter on the head, then decrypt the top starts with the skip beam."""
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * keys[:, :PRE]) % lp.N)
        for j in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c, k=keys[int(j)], off=0, sign=sign, model=model)
            if sc > best[0]:
                best = (float(sc), f"sign {sign:+d} start {int(j)} :: {lp.latin(list(p)[:30])}")
    return best


def _work(item: tuple) -> list[tuple]:
    clock, m, out, heads = item
    keys, rows = walk(clock, m, out), []
    for i, c, cn in heads:
        real, null = search(c, keys, d2.MODEL), search(cn, keys, d2.MODEL)
        rows.append((real[0], null[0], f"clock {clock} m {m} output {out}", i, real[1]))
    return rows


def main() -> None:
    """Run the planted controls, then every clock, modulus and output form on the heads and copies."""
    forms = [(c, m, o) for c in CLOCKS for m in range(2, 30) for o in OUTPUTS]
    print(f"python {sys.version.split()[0]}; forms {len(forms)}; searches {8 * len(forms)}", flush=True)
    rng = np.random.default_rng(419)
    best = -99.0
    for clock, m, out in (("phi(p)", 2, "phi(p)"), ("phi(p)", 7, "phi(p)"), ("p", 29, "p"), ("n", 13, "phi(p)")):
        keys, runs = walk(clock, m, out), []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=keys[off], off=0)
            runs.append(search(plant, keys, HELD)[0])
        best = max(best, *runs)
        print(f"controls {clock} {m} {out}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    heads = list(d2.CIPHERS)
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(*f, heads) for f in forms]) for r in part]
    k1.report(label=f"#419 self-decimated streams ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
