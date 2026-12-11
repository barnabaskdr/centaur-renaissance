"""Round #385: each page or segment keyed from its first rune by a hash stream of the previous unit's exact bytes
(runes, transcription, Latin, indices, or its JPEG at three alignments), skip beam, against permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.previous_unit_hash
"""

import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS

IMAGES = sorted((lp.RAW / "iddqd" / "liber-primus__images--unsolved").glob("*.jpg"), key=lambda p: int(p.stem))
HEAD, MIN_RUNES, BYTES = 200, 60, 1600


def runes(chunk: str) -> list[int]:
    """Return the rune indices of a text chunk, ignoring other characters."""
    return [lp.IDX[ch] for ch in chunk if ch in lp.IDX]


def seeds(chunk: str) -> dict[str, bytes]:
    """Return the previous unit as seed bytes in each form: runes, transcription, Latin, indices."""
    r = runes(chunk)
    return {
        "runes": "".join(lp.RUNES[x] for x in r).encode(),
        "transcription": chunk.encode(),
        "latin": lp.latin(r).encode(),
        "indices": bytes(r),
    }


def streams(seed: bytes) -> dict[str, list[int]]:
    """Return the mod-29 and rejection key streams of a seed under every hash and mode."""
    out = {}
    for algo, mode in itertools.product(d2.HASHES, ("chain", "counter")):
        raw = d2.stream(seed, algo, mode, BYTES)
        out[f"{algo} {mode} mod"] = [b % lp.N for b in raw]
        out[f"{algo} {mode} reject"] = [b % lp.N for b in raw if b < 232]
    return out


def units() -> list[tuple[str, list[int], dict[str, bytes]]]:
    """Return (name, its head, seeds from the unit before), for segments, pages and page images."""
    segs = list(TEXTS)
    out = []
    for i in lp.UNSOLVED:
        out.append((f"segment {i}", runes(segs[i])[:HEAD], seeds(segs[i - 1])))
    chunks = [p for i in lp.UNSOLVED for p in segs[i].split("%")]
    pages = [p for p in chunks if len(runes(p)) >= MIN_RUNES]
    for n, p in enumerate(pages):
        prev = seeds(pages[n - 1]) if n else seeds(segs[lp.UNSOLVED[0] - 1])
        for shift in range(3):
            at = n - 1 + shift
            if 0 <= at < len(IMAGES):
                prev[f"jpeg {shift}"] = IMAGES[at].read_bytes()
        out.append((f"page {n}", runes(p)[:HEAD], prev))
    return out


def search(c: list[int], seed: dict[str, bytes], model: lp.NGram) -> tuple[float, str]:
    """Return the best score and decrypt of a unit over every seed form and key stream."""
    best = (-99.0, "")
    for sn, s in seed.items():
        for name, k in streams(s).items():
            for sign in (1, -1):
                sc, p = decrypt(c, k=k, off=0, sign=sign, model=model)
                if sc > best[0]:
                    best = (float(sc), f"{sn} {name} sign {sign:+d} :: {lp.latin(list(p)[:30])}")
    return best


def _work(item: tuple) -> tuple:
    n, name, c, seed = item
    rng = np.random.default_rng(385 + n)
    real, null = search(c, seed, d2.MODEL), search(dshuffle(c, rng=rng), seed, d2.MODEL)
    return real[0], null[0], name, n, real[1]


def main() -> None:
    """Run the planted controls, then every unit keyed by its predecessor with permuted copies."""
    us = units()
    print(f"python {sys.version.split()[0]}; units {len(us)}; images {len(IMAGES)}", flush=True)
    rng = np.random.default_rng(385)
    t0 = time.perf_counter()
    runs, wrong = [], []
    for _ in range(10):
        s = int(rng.integers(0, len(PLAIN[3]) - HEAD))
        _, _, seed = us[int(rng.integers(0, len(us)))]
        k = streams(seed["runes"])["sha512 counter mod"]
        plant = k1.encipher(plain=PLAIN[3][s : s + HEAD], k=np.array(k), off=0)
        runs.append(search(plant, {"runes": seed["runes"]}, HELD)[0])
        wrong.append(search(plant, {"latin": seed["latin"]}, HELD)[0])
    print(f"controls {sorted(round(r, 3) for r in runs)}; wrong seed {max(wrong):.3f}", flush=True)
    print(
        f"{time.perf_counter() - t0:.1f}s; first units {[(n, len(c), len(s)) for n, c, s in us[:3] + us[-2:]]}",
        flush=True,
    )
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_work, [(n, name, c, seed) for n, (name, c, seed) in enumerate(us)]))
    k1.report(label=f"#385 previous unit's hash ({len(rows)} units)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
