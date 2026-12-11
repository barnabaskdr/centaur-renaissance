"""Round #322: the even and odd halves of each head decrypted alone with φ(p), p or a primer at offsets to 4,999,
scored by unigram log-probability, against permuted copies and a φ(p)/DIVINITY alternating plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.alternating_halves
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

OFFSETS, HALF = 5000, d2.HEAD // 2
KEYS = {"phi(p)": (P - 1) % lp.N, "p": P % lp.N} | {w: np.resize(np.array(runes(w)), 5600) for w in k1.PRIMERS}


def best(c: list[int], lu: np.ndarray) -> tuple[float, str]:
    """Return the best unigram score and description over both halves, keys, signs and offsets."""
    out = (-99.0, "")
    for par in (0, 1):
        h = np.array(c[par::2][:HALF])
        for name, s in KEYS.items():
            win = np.lib.stride_tricks.sliding_window_view(s[: OFFSETS + HALF - 1], HALF)
            for sign in (1, -1):
                d = (h[None, :] - sign * win) % lp.N
                sc = lu[d].mean(axis=1)
                j = int(np.argmax(sc))
                if sc[j] > out[0]:
                    out = (
                        float(sc[j]),
                        f"half {par} {name} sign {sign:+d} offset {j} :: {lp.latin(d[j][:30].tolist())}",
                    )
    return out


def main() -> None:
    """Plant an alternating control, then score every head and permuted copy against the line."""
    p = np.array(PLAIN[3][: d2.HEAD])
    c = p.copy()
    c[0::2] = (p[0::2] + KEYS["phi(p)"][1234 : 1234 + HALF]) % lp.N
    c[1::2] = (p[1::2] + KEYS["DIVINITY"][:HALF]) % lp.N
    ctrl = best(c=c.tolist(), lu=HELD.lu)
    rows = [(i, best(c=list(ci), lu=d2.MODEL.lu), best(c=list(cn), lu=d2.MODEL.lu)) for i, ci, cn in d2.CIPHERS]
    nmax = max(n[0] for _, _, n in rows)
    line = (nmax + ctrl[0]) / 2
    gate = ctrl[0] > nmax
    print(f"python {sys.version.split()[0]}; plant {ctrl[0]:.3f} ({ctrl[1]}); null max {nmax:.3f}; line {line:.3f}")
    for i, r, n in rows:
        print(f"   segment {i}: {r[0]:.3f} (null {n[0]:.3f}) {r[1]}")
    hits = [i for i, r, _ in rows if r[0] >= line]
    print(f"#322 gate {gate}; hits {hits if gate else 'n/a'}")


if __name__ == "__main__":
    main()
