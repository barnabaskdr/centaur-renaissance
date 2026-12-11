"""Round #285: the φ(prime) stream from every offset to 4,999 through the skip beam, scored by rune frequencies alone
so that a plaintext transposed before enciphering still shows, on the eight heads beside permuted copies, with a
plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.unigram_beam_scoring
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

OFFSETS = 5000
PHI = np.array([(p - 1) % lp.N for p in lp.primes(OFFSETS + 2 * d2.HEAD + 400)], dtype=np.int64)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]


def unigram(streams: list[list[int]]) -> lp.NGram:
    """Return an n-gram model whose trigram table repeats the unigram scores."""
    m = lp.NGram(streams)
    m.lt = np.broadcast_to(m.lu, (lp.N, lp.N, lp.N))
    return m


MODEL, HELD = unigram(PLAIN), unigram([s for n, s in enumerate(PLAIN) if n != 3])


def search(c: list[int], model: lp.NGram) -> tuple[float, str]:
    """Return the best unigram-scored skip decrypt over every offset and both signs."""
    best = (-99.0, "")
    for sign in (1, -1):
        for o in range(OFFSETS):
            sc, p = decrypt(c, k=PHI[o : o + len(c) + 400], off=0, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {o} :: {lp.latin(p[:30])}")
    return best


def _work(item: tuple[int, list[int], list[int]]) -> tuple[float, float, int, str]:
    i, c, cn = item
    real, null = search(c=c, model=MODEL), search(c=cn, model=MODEL)
    return real[0], null[0], i, real[1]


def main() -> None:
    """Plant a column-transposed control, then search every head and permuted copy over a pool."""
    head = PLAIN[3][: d2.HEAD]
    moved = [r for col in range(7) for r in head[col::7]]
    ctrl = search(c=k1.encipher(plain=moved, k=PHI[3000:], off=0), model=HELD)[0]
    print(f"python {sys.version.split()[0]}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, d2.CIPHERS))
    nmax = max(r[1] for r in rows)
    mid = (nmax + ctrl) / 2
    hits = [r for r in rows if r[0] >= mid]
    print(
        f"#285 φ(prime) by rune frequencies ({len(rows)} heads): control {ctrl:.3f} (above null max {ctrl > nmax});"
        f" real max {max(r[0] for r in rows):.3f}, null max {nmax:.3f}, midpoint {mid:.3f}; hits {len(hits)}"
    )
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) segment {r[2]} {r[3]}")


if __name__ == "__main__":
    main()
