"""Round #523: every OEIS sequence of at least MIN terms as a key, terms mod 29, entered at any term, through a 30-rune
prefilter and the skip beam. A decrypt stops at 80% of the key's remaining length; a short decrypt scores noisier,
which the difference-permuted copies carry as the null.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.modular_orbit_keys.oeis_sequences
"""

import gzip
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, PRE
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

N, MIN, TOP, PLANTS = lp.N, 60, 40, 10
STRIPPED = lp.RAW / "corpora" / "oeis" / "stripped.gz"


def sequences() -> tuple[list[str], list[np.ndarray]]:
    """Read the OEIS stripped file and return the names and mod-29 terms of sequences with MIN terms."""
    names, keys = [], []
    with gzip.open(STRIPPED, "rt", encoding="ascii") as f:
        for ln in f:
            if not ln.startswith("A"):
                continue
            name, terms = ln.split(" ", 1)
            t = [int(x) % N for x in terms.strip().strip(",").split(",") if x]
            if len(t) >= MIN:
                names.append(name)
                keys.append(np.array(t, dtype=np.int64))
    return names, keys


_NAMES, _KEYS = sequences()
_ROWS = np.array([(s, e) for s, k in enumerate(_KEYS) for e in range(len(k) - MIN + 1)], dtype=np.int64)
_WIN = np.stack([_KEYS[s][e : e + PRE] for s, e in _ROWS]).astype(np.int8)


def search(c: list[int], model: lp.NGram) -> dict[int, tuple[float, str]]:
    """Prefilter every sequence entry at both signs, then decrypt the best, per sign."""
    out, a = {}, np.array(c)
    for sign in (1, -1):
        pre = model.score_batch((a[:PRE][None, :] - sign * _WIN.astype(np.int64)) % N)
        best = (-99.0, "")
        for j in np.argsort(-pre)[:TOP]:
            s, e = (int(x) for x in _ROWS[j])
            k = _KEYS[s][e:]
            sc, p = decrypt(c[: min(len(c), int(0.8 * len(k)))], k=k, off=0, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"{_NAMES[s]} from term {e}, {len(p)} runes :: {lp.latin(list(p)[:30])}")
        out[sign] = best
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn = item
    real, null = search(c, d2.MODEL), search(cn, d2.MODEL)
    return [(real[s][0], null[s][0], f"sign {s:+d}", i, real[s][1]) for s in real]


def _plant(seed: int) -> float:
    rng = np.random.default_rng(seed)
    k = _KEYS[int(rng.integers(len(_KEYS)))]
    n = int(0.8 * len(k))
    s = int(rng.integers(0, len(PLAIN[3]) - n))
    c = k1.encipher(plain=PLAIN[3][s : s + n], k=k, off=0) + rng.integers(N, size=d2.HEAD).tolist()
    return search(c[: d2.HEAD], HELD)[1][0]


def main() -> None:
    """Run the planted controls, then search every head and report against the best control."""
    lens = np.array([len(k) for k in _KEYS])
    print(f"sequences {len(_KEYS)} of {MIN}+ terms (median {int(np.median(lens))}); entries {len(_ROWS)}", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(_plant, range(5230, 5230 + PLANTS)))
        print(
            f"controls {sorted(round(r, 3) for r in runs)}: {sum(r >= k1.HIT for r in runs)} reach the line", flush=True
        )
        if os.environ.get("CONTROLS_ONLY"):
            return
        rows = [r for part in pool.map(_work, d2.CIPHERS) for r in part]
    k1.report(label=f"#523 OEIS sequences ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    sys.exit(main())
