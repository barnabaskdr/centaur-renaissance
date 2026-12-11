"""Round #468: a two-round Feistel network over a segment, L' = L + H(R), R' = R + H(L'). R decrypts under a stream of
H(L'), which the page shows, so a skip beam reads R's first 200 runes; six hashes, three byte forms, either half.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.feistel_segment
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.hash_and_cipher_keys.all_or_nothing_package import BYTES, FORMS, seed
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle

USES = ("chain mod", "chain reject", "counter mod", "counter reject")
ORDERS = ("masked half second", "masked half first")
SPLITS = ("half", "word")


def stream(body: list[int], form: str, algo: str, use: str) -> np.ndarray:
    """Return the hash-stream key of a half in the given byte form, hash and reading."""
    mode, read = use.split()
    raw = d2.stream(seed(body, form), algo, mode, BYTES)
    return np.array([b % lp.N for b in raw if read == "mod" or b < 232], dtype=np.int64)


def parts(c: list[int], at: int, order: str) -> tuple[list[int], list[int]]:
    """The half that seeds H, and the head of the half it masks."""
    a, b = c[:at], c[at:]
    return (a, b[: d2.HEAD]) if order == ORDERS[0] else (b, a[: d2.HEAD])


def search(c: list[int], at: dict[str, int], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Return the best score and decrypt per split, order, form, hash, reading and sign."""
    out = {}
    for split, order, form, algo, use, sign in itertools.product(SPLITS, ORDERS, FORMS, d2.HASHES, USES, (1, -1)):
        src, head = parts(c, at[split], order)
        sc, p = decrypt(head, k=stream(src, form, algo, use), off=0, sign=sign, model=model)
        out[f"{split}, {order}, {form}, {algo}, {use}, sign {sign:+d}"] = (float(sc), lp.latin(list(p)[:30]))
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, at, seed_ = item
    cn = dshuffle(np.array(c), rng=np.random.default_rng(seed_))
    real, null = search(c, at, d2.MODEL), search(cn, at, d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def _control(item: tuple) -> float:
    c, at = item
    return max(v[0] for v in search(c, at, HELD).values())


def plant(rng: np.random.Generator) -> tuple[list[int], dict[str, int]]:
    """Build a planted two-round Feistel segment and its split points."""
    s = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
    left = rng.integers(0, lp.N, d2.HEAD).tolist()
    form, use = FORMS[int(rng.integers(3))], USES[int(rng.integers(4))]
    algo = d2.HASHES[int(rng.integers(len(d2.HASHES)))]
    right = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=stream(left, form, algo, use), off=0)
    return left + right, {"half": d2.HEAD, "word": d2.HEAD}


def main() -> None:
    """Run the planted controls, then every segment split on the heads and permuted copies."""
    rng, segs = np.random.default_rng(468), lp.segments()
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(_control, [plant(rng) for _ in range(30)]))
        print(f"controls: {sorted(round(r, 3) for r in runs)}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        jobs = []
        for i in lp.UNSOLVED:
            if i == 10:
                continue
            words = segs[i][0]
            c, ends = [r for w in words for r in w], np.cumsum([len(w) for w in words])
            half = len(c) // 2
            jobs.append(
                (i, c, {"half": half, "word": int(ends[np.argmin(abs(ends - half))])}, int(rng.integers(1 << 30)))
            )
        rows = [r for part in pool.map(_work, jobs) for r in part]
    k1.report(label=f"#468 two-round Feistel ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    sys.exit(main())
