"""Round #344: #334's model-free skip decrypts under φ(p_n), p_n and the primers, written in Latin letters and scored
by the best mean column IoC over periods 1 to 20, beside permuted copies and a CICADA-Vigenère Latin plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.skip_decrypt_scoring.skip_decrypt_head_scan import OFFSETS, scan
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

ALPHA = sorted(set("".join(lp.LATIN)))
LETTER = {ch: n for n, ch in enumerate(ALPHA)}
SPELL = [[LETTER[ch] for ch in s] for s in lp.LATIN]
PERIODS = range(1, 21)


def keys() -> dict[str, np.ndarray]:
    """Return the φ(p_n), p_n and primer key streams mod 29."""
    out = {"phi(p_n)": (P - 1) % lp.N, "p_n": P % lp.N}
    for w in k1.PRIMERS:
        r = runes(w)
        out[w] = np.array(r * (len(P) // len(r) + 1), dtype=np.int64)[: len(P)]
    return out


def columns(x: list[int]) -> float:
    """Return the best mean column IoC over the periods, scaled by the alphabet size."""
    a, best = np.array(x), 0.0
    for p in PERIODS:
        v = []
        for j in range(p):
            c = np.bincount(a[j::p], minlength=len(ALPHA))
            m = c.sum()
            v.append((c * (c - 1)).sum() / (m * (m - 1)))
        best = max(best, float(np.mean(v)) * len(ALPHA))
    return best


def stat(c: list[int], k: np.ndarray) -> tuple[float, int]:
    """Return the highest Latin-letter column IoC over a key's decrypts, and its offset."""
    _, dec = scan(c=c, k=k)
    vals = [columns(x=[ch for r in row for ch in SPELL[r]]) for row in dec]
    t = int(np.argmax(vals))
    return vals[t], t


def _work(item: tuple[int, list[int], list[int], str]) -> tuple:
    i, c, cn, name = item
    k = keys()[name]
    (rv, rt), (nv, _) = stat(c=c, k=k), stat(c=cn, k=k)
    return rv, nv, name, i, f"sign {'+-'[rt // OFFSETS]} offset {rt % OFFSETS}"


def plant() -> list[int]:
    """Return segment 4's head Vigenère-enciphered in Latin letters with CICADA under φ(p_n)."""
    key, out, j = "CICADA", [], 0
    for w in lp.plain_segments()[3]:
        s = ""
        for ch in lp.latin(list(w)):
            s += chr((ord(ch) - 65 + ord(key[j % 6]) - 65) % 26 + 65)
            j += 1
        out += runes(s)
    return k1.encipher(plain=out[: d2.HEAD], k=keys()["phi(p_n)"], off=1234)


def main() -> None:
    """Gate on the plant, then score every segment, stream and permuted copy against the line."""
    pv, pt = stat(c=plant(), k=keys()["phi(p_n)"])
    ok = pt == 1234
    print(f"python {sys.version.split()[0]}; letters {len(ALPHA)}; plant {pv:.3f} at index {pt}; gate {ok}", flush=True)
    items = [(i, list(c), list(cn), name) for i, c, cn in d2.CIPHERS for name in keys()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, items))
    nmax = max(r[1] for r in rows)
    line = (nmax + pv) / 2
    hits = [r for r in rows if r[0] > nmax and r[0] >= line]
    print(f"#344 null pool max {nmax:.3f}; line {line:.3f}; real max {max(r[0] for r in rows):.3f}; hits {len(hits)}")
    for r in sorted(rows, reverse=True)[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
