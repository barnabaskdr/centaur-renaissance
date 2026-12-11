"""Roadmap #002.2-#002.4: are the book's own numbers the key under a doublet-avoiding rule? Each source
(liber_primus.md, 2014.md, magicsquares) becomes a key mod 29 under the rules none, skip key or redraw, its lag-1
difference shape compared with the unsolved pages'. Also prints pages 49-51's base-60 statistics.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.shared_engines.book_number_keys
"""

import re
import sys
from collections import Counter

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.core.doublet_avoidance import diffs, encipher
from liber_primus.keysearch.grid_and_square_ciphers import magic_square_key as squarekey

B60 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwx"
SQ15 = [3258, 3222, 3152, 3038, 3278, 3299, 3298, 2838, 3288, 3294, 3296, 2472, 4516, 1206, 708, 1820]
CHI_5PCT = 27 + 1.645 * np.sqrt(54)


def base60_pages():
    """Return each of pages 49 to 51's base-60 pairs decoded to byte values."""
    text = lp.SCREAM.read_text(encoding="utf-8")
    out = {}
    for page, head in (("49", "## 66.jpg - 49.jpg"), ("50", "## 67.jpg - 50.jpg"), ("51", "## 68.jpg - 51.jpg")):
        block = text[text.index(head) :].split("dec", 1)[0]
        pairs = re.findall(r"\b([0-4][0-9A-Za-x])\b", block.split("\n", 2)[2])
        out[page] = [B60.index(a) * 60 + B60.index(b) for a, b in pairs]
    return out


def hex2014():
    """Return the distinct 512-digit hex blocks of 2014.md as bytes."""
    text = (lp.RAW / "cicada3301" / "2014.md").read_text(encoding="utf-8")
    return [bytes.fromhex(h) for h in dict.fromkeys(re.findall(r"[0-9a-f]{512}", text))]


def gp_word_sums():
    """Return the Gematria Primus prime sum of every plaintext word."""
    gp = lp.primes(29)
    return [sum(gp[r] for r in w) for ws in lp.plain_segments() for w in ws]


def main():
    """Print the base-60 byte statistics, then test each number source under the three rules."""
    b60 = base60_pages()
    allb = [x for p in ("49", "50", "51") for x in b60[p]]
    print(
        f"base-60 pairs: {', '.join(f'page {p} {len(v)}' for p, v in b60.items())}; total {len(allb)}; "
        f"max value {max(allb)}; first bytes {bytes(allb[:8]).hex()}"
    )
    c = Counter(allb)
    expect_distinct = 256 * (1 - (255 / 256) ** len(allb))
    nib = np.bincount([x >> 4 for x in allb] + [x & 15 for x in allb], minlength=16)
    chi_nib = float(((nib - nib.mean()) ** 2 / nib.mean()).sum())
    print(
        f"  distinct values {len(c)} (uniform random bytes would give {expect_distinct:.1f}); nibble chi-square "
        f"{chi_nib:.1f} (df 15, 5% about 25.0); most common {c.most_common(3)}"
    )

    sources = {
        "base-60 bytes, pages 49-51": allb,
        "base-60 bytes, pages 49 and 51": b60["49"] + b60["51"],
        **{f"2014 hex string {i + 1}": list(h) for i, h in enumerate(hex2014())},
        "GP sums of solved plaintext words": gp_word_sums(),
        "9133 and 5243, digits": [9, 1, 3, 3, 5, 2, 4, 3],
        "9133, 5243 and 3301 mod 29": [9133, 5243, 3301],
        "page-15 square, rows": SQ15,
        "page-15 square, 3301 - x": [abs(3301 - x) for x in SQ15],
        **{
            f"magic square {i + 1}, {name}": list(v)
            for i, sq in enumerate(squarekey.squares())
            for name, v in squarekey.readings(sq).items()
        },
    }
    segs = lp.segments()
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    obs = diffs([[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED])
    share = obs[0] / obs.sum()
    nz = obs[1:]
    print(
        f"\nobserved doublet share {share:.4f}; key source, rule: doublet share; chi-square vs observed "
        f"(df 27, 5% {CHI_5PCT:.1f})"
    )
    for name, src in sources.items():
        k = [x % lp.N for x in src]

        def key(length, k=k):
            off = avoid.RNG.randrange(len(k))
            return [k[(off + j) % len(k)] for j in range(length)]

        base = diffs(
            [encipher(plain=s, key=key(3 * len(s)), rule="none", rate=0) for s in plain for _ in range(avoid.REPEATS)]
        )
        rate = max(1 - share / (base[0] / base.sum()), 0)
        row = []
        for rule in ("none", "skip key", "redraw"):
            sim = diffs(
                [
                    encipher(plain=s, key=key(3 * len(s)), rule=rule, rate=rate)
                    for s in plain
                    for _ in range(avoid.REPEATS)
                ]
            )
            exp = sim[1:] / sim[1:].sum() * nz.sum()
            row.append(f"{rule} {sim[0] / sim.sum():.4f} {float(np.sum((nz - exp) ** 2 / exp)):7.1f}")
        print(f"  {name:38s} (len {len(k):3d}): " + "; ".join(row))


if __name__ == "__main__":
    sys.exit(main())
