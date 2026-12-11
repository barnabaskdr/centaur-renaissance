"""Round #414: a reverse onion, each unit keyed by a hash stream of the unit after it, or of all the text before it, or
of the solved plaintext, with #385's seeds, streams and search. The book would be enciphered last to first.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.reverse_onion
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.hash_and_cipher_keys.previous_unit_hash import (
    HEAD,
    IMAGES,
    MIN_RUNES,
    _work,
    runes,
    search,
    seeds,
    streams,
)
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS


def solved_seed() -> dict[str, bytes]:
    """Return the solved plaintext as seed bytes in runes, Latin and index forms."""
    r = [x for s in PLAIN for x in s]
    return {
        "solved runes": "".join(lp.RUNES[x] for x in r).encode(),
        "solved latin": lp.latin(r).encode(),
        "solved indices": bytes(r),
    }


def units() -> list[tuple[str, list[int], dict[str, bytes]]]:
    """Return (name, its head, seeds from the unit after, the text before, or the solved plaintext)."""
    segs = list(TEXTS)
    out = []
    for i in lp.UNSOLVED:
        out.append((f"segment {i}, next", runes(segs[i])[:HEAD], seeds(segs[i + 1])))
        out.append((f"segment {i}, all before", runes(segs[i])[:HEAD], seeds("".join(segs[:i]))))
    chunks = [p for i in lp.UNSOLVED for p in segs[i].split("%")]
    pages = [p for p in chunks if len(runes(p)) >= MIN_RUNES]
    for n, p in enumerate(pages[:-1]):
        nxt = seeds(pages[n + 1])
        for shift in range(3):
            at = n + shift
            if 0 <= at < len(IMAGES):
                nxt[f"jpeg {shift}"] = IMAGES[at].read_bytes()
        out.append((f"page {n}, next", runes(p)[:HEAD], nxt))
    first = lp.UNSOLVED[0]
    out.append((f"segment {first}, solved plaintext", runes(segs[first])[:HEAD], solved_seed()))
    out.append(("page 0, solved plaintext", runes(pages[0])[:HEAD], solved_seed()))
    return out


def main() -> None:
    """Run the planted controls, then every unit keyed by its successor, its prefix or the solved text."""
    us = units()
    print(f"python {sys.version.split()[0]}; units {len(us)}", flush=True)
    rng = np.random.default_rng(414)
    runs, wrong = [], []
    for _ in range(10):
        s = int(rng.integers(0, len(PLAIN[3]) - HEAD))
        seed = us[int(rng.integers(0, len(us)))][2]
        name = next(iter(seed))
        k = streams(seed[name])["sha512 counter mod"]
        plant = k1.encipher(plain=PLAIN[3][s : s + HEAD], k=np.array(k), off=0)
        runs.append(search(plant, {name: seed[name]}, HELD)[0])
        other = list(seed)[-1] if list(seed)[-1] != name else "other"
        wrong.append(search(plant, {other: seed.get(other, b"other")}, HELD)[0])
    print(f"controls {sorted(round(r, 3) for r in runs)}; wrong seed {max(wrong):.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_work, [(n, name, c, seed) for n, (name, c, seed) in enumerate(us)]))
    k1.report(label=f"#414 reverse onion ({len(rows)} units)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
