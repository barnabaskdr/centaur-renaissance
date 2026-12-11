"""Round #465: per-rune Pohlig–Hellman on the prime values, c = P⁻¹(P(p)^e mod M) or P⁻¹(P(p)·s mod M), cycle-walked
back into the Gematria primes, so each key value is a permutation of the runes. e or s comes from a stream; a table
per key value drives #442's three windows and a skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.pohlig_hellman_prime_values
"""

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, WINDOWS
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N, MODULI, RATE, BEAM = lp.N, (113, 127, 131), 0.81, 4
VALUES = np.array(lp.primes(N), dtype=np.int64)
RUNE = {int(v): r for r, v in enumerate(VALUES)}
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))


def permutation(step) -> np.ndarray:
    """The rune map of a permutation of Z_M, walked until the value is a Gematria prime."""
    out = np.zeros(N, dtype=np.int64)
    for r, v in enumerate(VALUES.tolist()):
        x = step(v)
        while x not in RUNE:
            x = step(x)
        out[r] = RUNE[x]
    return out


def tables(m: int) -> dict[str, np.ndarray]:
    """Return the power and times permutation tables over the rune primes for a modulus."""
    units = [e for e in range(1, m - 1) if math.gcd(e, m - 1) == 1]
    power = np.array([permutation(lambda x, e=e: pow(x, e, m)) for e in units])
    times = np.array([permutation(lambda x, s=s: x * s % m) for s in range(1, m)])
    return {"power": power, "times": times}


def raw() -> dict[str, np.ndarray]:
    """Return the raw key streams: phi(p_n), p_n and the primers repeated."""
    out = {"phi(p_n)": P[:SIZE] - 1, "p_n": P[:SIZE]}
    for w in k1.PRIMERS:
        v = VALUES[runes(w)]
        out[w] = np.resize(v, SIZE)
    return out


def inverse(t: np.ndarray) -> np.ndarray:
    """Return the row-wise inverse of a table of permutations."""
    out = np.zeros_like(t)
    np.put_along_axis(out, t, np.arange(N)[None, :].repeat(len(t), 0), axis=1)
    return out


def decrypt(c, *, idx, t, ti, model):
    """Decrypt a ciphertext with a skip beam over the permutation tables and the key indices."""
    beams: list[tuple] = [(0.0, 0, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            a, b = int(idx[j % len(idx)]), int(idx[(j + 1) % len(idx)])
            opts = [(int(ti[a, ci]), j + 1)]
            if i and ci != c[i - 1]:
                q = int(ti[b, ci])
                if int(t[a, q]) == c[i - 1]:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][2]


def search(c, keys, model) -> dict[str, tuple[float, str]]:
    """Each key (index stream, table, inverse), #442's windows."""
    out, a = {}, np.array(c)
    for name, (idx, t, ti) in keys.items():
        win = np.lib.stride_tricks.sliding_window_view(idx[: OFFSETS + PRE + 60], PRE)
        starts = set()
        for w in WINDOWS:
            pre = model.score_batch(ti[win, a[w : w + PRE]])
            starts |= {int(j) - w - b for j in np.argsort(-pre)[:TOP] for b in range(w // 20 + 1) if int(j) >= w + b}
        best = (-99.0, "")
        for j in starts:
            sc, p = decrypt(c, idx=idx[j:], t=t, ti=ti, model=model)
            if sc > best[0]:
                best = (sc, f"offset {j} :: {lp.latin(list(p[:30]))}")
        out[name] = best
    return out


def encipher(plain, *, idx, t, rng) -> list[int]:
    """Encipher a plaintext through the permutation tables, inserting doublets at the observed rate."""
    out: list[int] = []
    j = 0
    for p in plain:
        v = int(t[idx[j], p])
        if out and v == out[-1] and rng.random() < RATE:
            j += 1
            v = int(t[idx[j], p])
        j += 1
        out.append(v)
    return out


def keyset() -> dict[str, tuple]:
    """Return every key stream with its table and inverse for all moduli and forms."""
    out = {}
    streams = raw()
    for m in MODULI:
        for form, t in tables(m).items():
            ti = inverse(t)
            for name, s in streams.items():
                idx = s % len(t)
                out[f"{form} mod {m}, {name}, forward"] = (idx, t, ti)
                out[f"{form} mod {m}, {name}, back"] = (idx, ti, t)
    return out


def cipher_ioc(idx: np.ndarray, *, t: np.ndarray) -> float:
    """Return the IoC a key stream gives to enciphered solved text through its tables."""
    use = np.bincount(idx, minlength=len(t)) / len(idx)
    c = np.zeros(N)
    for e, w in enumerate(use):
        np.add.at(c, t[e], w * SOLVED)
    return float(N * c @ c)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c, ks, d2.MODEL), search(cn, ks, d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the controls and the Pohlig–Hellman search on the heads and nulls."""
    ks = keyset()
    print(f"keys {len(ks)}", flush=True)
    rng = np.random.default_rng(465)
    best, low = -99.0, 99
    for name, key in ks.items():
        idx, t, _ = key
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = encipher(PLAIN[3][s : s + d2.HEAD], idx=idx[off:], t=t, rng=rng)
            runs.append(search(plant, {name: key}, HELD)[name][0])
        best, reach = max(best, *runs), sum(r >= -4.5 for r in runs)
        low = min(low, reach)
        print(
            f"controls {name}, cipher ioc {cipher_ioc(idx, t=t):.4f}: {reach}, {min(runs):.3f}, {max(runs):.3f}",
            flush=True,
        )
    print(f"controls: lowest reach {low}, best {best:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#465 Pohlig–Hellman ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
