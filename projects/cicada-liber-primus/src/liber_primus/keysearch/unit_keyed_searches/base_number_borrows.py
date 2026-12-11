"""Round #316: each head read as a base-29 number minus φ(p), p or a primer as a number (borrows from the least
significant end, either reading order, incoming borrow 0 or 1) at offsets to 4,999, scored directly against copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.base_number_borrows
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

OFFSETS = 5000
LENGTH = OFFSETS + d2.HEAD
STREAMS = {"phi(p)": (P - 1) % lp.N, "p": P % lp.N} | {w: np.resize(np.array(runes(w)), LENGTH) for w in k1.PRIMERS}


def subtract(c: np.ndarray, *, k: np.ndarray, borrow: int) -> np.ndarray:
    """Return the base-29 difference of the ciphertext and each key window, with borrows."""
    m, b = np.zeros_like(k), np.full(len(k), borrow)
    for j in range(c.shape[-1] - 1, -1, -1):
        d = c[j] - k[:, j] - b
        m[:, j], b = d % lp.N, (d < 0).astype(np.int64)
    return m


def best(c: list[int], model: lp.NGram) -> tuple[float, str]:
    """Return the best score and description over keys, reading orders, borrows and offsets."""
    out = (-99.0, "")
    for name, s in STREAMS.items():
        win = np.lib.stride_tricks.sliding_window_view(s[:LENGTH], len(c))[:OFFSETS]
        for order in ("reading", "reversed"):
            cc = np.array(c if order == "reading" else c[::-1])
            kk = win if order == "reading" else win[:, ::-1]
            for borrow in (0, 1):
                m = subtract(c=cc, k=kk, borrow=borrow)
                m = m if order == "reading" else m[:, ::-1]
                sc = model.score_batch(m)
                j = int(np.argmax(sc))
                if sc[j] > out[0]:
                    out = (float(sc[j]), f"{name} {order} borrow {borrow} offset {j} :: {lp.latin(m[j][:30].tolist())}")
    return out


def main() -> None:
    """Plant a carry-added control, then score every head and permuted copy."""
    p, k = np.array(PLAIN[3][: d2.HEAD]), STREAMS["phi(p)"][1234 : 1234 + d2.HEAD]
    c, carry = np.zeros_like(p), 0
    for j in range(len(p) - 1, -1, -1):
        s = p[j] + k[j] + carry
        c[j], carry = s % lp.N, s // lp.N
    ctrl = best(c=c.tolist(), model=HELD)[0]
    print(f"python {sys.version.split()[0]}; streams {len(STREAMS)}; control {ctrl:.3f}", flush=True)
    rows = []
    for i, ci, cn in d2.CIPHERS:
        r, n = best(c=list(ci), model=d2.MODEL), best(c=list(cn), model=d2.MODEL)
        rows.append((r[0], n[0], "carry subtraction", i, r[1]))
        print(f"   segment {i}: {r[0]:.3f} null {n[0]:.3f}", flush=True)
    k1.report(label=f"#316 base-29 subtraction with borrows ({len(rows)} heads)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
