"""Round #540: a 5-bit hash keystream whose values 29-31 write an unchecked random rune. Values 0-28 add to the
plaintext and redraw on a would-be doublet after a real rune. #004.2's seeds and hashes, as byte & 31 or packed
5-bit groups; a beam decodes the first 200 runes per segment. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.hash_null_runes
"""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, BEAM = lp.N, 4
NBYTES = 4 * (d2.HEAD + d2.OFFSETS) + 64


def fivebit(raw: bytes) -> list[int]:
    """Return the packed 5-bit groups of a byte string as integers."""
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    usable = len(bits) // 5 * 5
    return (bits[:usable].reshape(-1, 5) @ np.array([16, 8, 4, 2, 1])).tolist()


def streams(seed: bytes) -> list[tuple[str, list[int]]]:
    """Return the named 5-bit keystreams of a seed under every hash and mode."""
    out = []
    for algo in d2.HASHES:
        for mode in ("chain", "counter"):
            raw = d2.stream(seed, algo, mode, NBYTES)
            out += [(f"{algo} {mode} &31", [b & 31 for b in raw]), (f"{algo} {mode} 5-bit", fivebit(raw))]
    return out


def encipher(p: list[int], *, k: list[int], off: int, rng: np.random.Generator) -> list[int]:
    """Encipher with values 29-31 writing random null runes and doublets redrawn."""
    out, real, j = [], [], off
    for x in p:
        while True:
            v = k[j]
            j += 1
            if v >= N:
                out.append(int(rng.integers(N)))
                real.append(False)
                continue
            y = (x + v) % N
            if out and real[-1] and y == out[-1]:
                continue
            out.append(y)
            real.append(True)
            break
    return out


def decode(c: list[int], *, k: list[int], off: int, sign: int, model: lp.NGram) -> tuple[float, tuple]:
    """Decode by beam with real, skip and null moves over a 5-bit key stream."""
    beams = [(0.0, off, False, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, prev_real, p in beams:
            if j + 1 >= len(k):
                continue
            v = k[j]
            if v >= N:
                nxt.append((sc, j + 1, False, p))
                continue
            opts = []
            if not (prev_real and ci == c[i - 1]):
                opts.append(((ci - sign * v) % N, j + 1))
            if prev_real and ci != c[i - 1] and k[j + 1] < N:
                q = (ci - sign * k[j + 1]) % N
                if (q + sign * v) % N == c[i - 1]:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, True, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
        if not beams:
            return -99.0, ()
    sc, _, _, p = beams[0]
    return (sc / len(p), p) if p else (-99.0, ())


def best_over(c: list[int], *, k: list[int], model: lp.NGram) -> tuple[float, str]:
    """Return the best score and decode of a head over all signs and offsets."""
    best = (-99.0, "")
    for sign in (1, -1):
        for off in range(d2.OFFSETS):
            sc, p = decode(c, k=k, off=off, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {off} :: {lp.latin(list(p[:30]))}")
    return best


def work(seed: bytes) -> list[tuple]:
    """Return the scores of every stream of a seed on every head and its permuted copy."""
    out = []
    for name, k in streams(seed):
        for i, c, cn in d2.CIPHERS:
            sc, desc = best_over(c, k=k, model=d2.MODEL)
            scn, _ = best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, seed[:40], name, i, desc))
    return out


def control() -> None:
    """Run the planted controls through the null-rune decoder."""
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    rng = np.random.default_rng(540)
    for name in ("sha256 chain 5-bit", "sha512 counter &31"):
        k = dict(streams(b"A WARNING"))[name]
        c = encipher(d2.plain[3][: d2.HEAD], k=k, off=5, rng=rng)[: d2.HEAD]
        doublets = sum(a == b for a, b in itertools.pairwise(c))
        sc, desc = best_over(c, k=k, model=held)
        print(
            f"control {name}: {doublets} doublets in {len(c)}; {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}", flush=True
        )


def main() -> None:
    """Run the controls and, at the real stage, the hash seeds over all streams."""
    stage = os.environ["STAGE"]
    control()
    if stage != "real":
        return
    rules_clean("540")
    sd = d2.seeds()
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, sd, chunksize=4) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"seeds {len(sd)}; decodes {len(rows)} real, {len(rows)} null; hit at {d2.HIT}", flush=True)
    print(f"real max {real.max():.3f}, null max {null.max():.3f}, real hits {(real >= d2.HIT).sum()}", flush=True)
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} seg {r[4]} {r[2]!r} {r[3]} {r[5]}", flush=True)


if __name__ == "__main__":
    main()
