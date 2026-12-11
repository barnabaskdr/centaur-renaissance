"""If a doublet marks one plaintext rune r (as in prime_differential.py), the doublet rate by word position must follow
r's share there. English runes from Pride and Prejudice (Gutenberg 1342, Gematria Primus digraphs, ING as one rune)
give each rune's positional shares; compare with the unsolved pages.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.additive_keys.marker_rune
"""

import re
import sys

import numpy as np
from scipy.stats import poisson

from liber_primus.bounds.additive_keys.prime_differential import positions
from liber_primus.core import gematria as lp

BOOK = lp.RAW / "gutenberg" / "pg1342.txt"
DIGRAPHS = [
    ("ING", "NG"),
    ("TH", "TH"),
    ("EO", "EO"),
    ("NG", "NG"),
    ("OE", "OE"),
    ("AE", "AE"),
    ("IA", "IA"),
    ("IO", "IA"),
    ("EA", "EA"),
]
SINGLE = {"K": "C", "Q": "C", "V": "U", "Z": "S"}


def runes(word):
    """Transliterate an English word into Gematria Primus rune indices, digraphs first."""
    out, i = [], 0
    while i < len(word):
        for d, name in DIGRAPHS:
            if word.startswith(d, i):
                out.append(lp.LATIN.index(name))
                i += len(d)
                break
        else:
            out.append(lp.LATIN.index(SINGLE.get(word[i], word[i])))
            i += 1
    return out


def main():
    """Compare unsolved doublet rates by word position with English per-rune positional shares."""
    text = BOOK.read_text(encoding="utf-8")
    body = text[text.index("*** START") : text.index("*** END")].upper()
    words = [runes(w) for w in re.findall(r"[A-Z]+", body[body.index("\n") :])]
    er, ep = np.array([r for w in words for r in w]), positions(words)
    segs = lp.segments()
    uw = [w for i in lp.UNSOLVED for w in segs[i][0]]
    ur, up = np.array([r for w in uw for r in w]), positions(uw)
    dbl = np.r_[False, ur[1:] == ur[:-1]]
    valid = np.r_[False, np.ones(len(ur) - 1, bool)]
    obs = [int(dbl[valid & (up == k)].sum()) for k in range(3)]
    n = [int((valid & (up == k)).sum()) for k in range(3)]
    print(
        f"python {sys.version.split()[0]}; English runes {len(er)}; unsolved doublets by position (initial, internal, "
        f"final) {obs} of {n}"
    )
    rows = []
    for r in range(lp.N):
        share = [float(np.mean(er[ep == k] == r)) for k in range(3)]
        exp = [s * m for s, m in zip(share, n, strict=False)]
        ll = sum(poisson.logpmf(o, max(e, 1e-9)) for o, e in zip(obs, exp, strict=False))
        rows.append((ll, lp.LATIN[r], share, exp))
    rows.sort(reverse=True)
    for ll, name, share, exp in rows[:6]:
        print(
            f"   r {name:3s}: shares {share[0]:.4f} {share[1]:.4f} {share[2]:.4f}; expected doublets "
            f"{exp[0]:.1f} {exp[1]:.1f} {exp[2]:.1f}; log-likelihood {ll:.1f}"
        )
    flat = [sum(obs) / sum(n) * m for m in n]
    print(
        f"   position-independent rate: expected {flat[0]:.1f} {flat[1]:.1f} {flat[2]:.1f}; log-likelihood "
        f"{sum(poisson.logpmf(o, e) for o, e in zip(obs, flat, strict=False)):.1f}"
    )


if __name__ == "__main__":
    sys.exit(main())
