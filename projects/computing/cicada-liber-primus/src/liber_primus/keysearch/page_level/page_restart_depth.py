"""Is one key restarted at every page of the unsolved segments? Pages split at the iddqd '%' marker; under a shared
restarted additive key, page pairs coincide at aligned positions at the plaintext rate (Friedman's kappa). Pooled
over all page pairs at offset 0, overall and over the first 50 runes (robust to a later desync by a doublet skip).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.page_restart_depth
"""

import re
import sys
from itertools import combinations

import numpy as np

from liber_primus.core import gematria as lp

N = 29
HEAD = 50


def pages():
    """Return the unsolved pages of at least HEAD runes as (segment, rune array) pairs."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    out = []
    for i, seg in enumerate(body.split("$")[:-1]):
        if i not in lp.UNSOLVED:
            continue
        for pg in seg.split("%"):
            runes = [lp.IDX[c] for c in re.sub(r"[-.&§/]+", "", pg) if c in lp.IDX]
            if len(runes) >= HEAD:
                out.append((i, np.array(runes)))
    return out


def main():
    """Pool aligned coincidences over page pairs and print the rate against in-depth and random."""
    kp = lp.ioc([r for ws in lp.plain_segments() for w in ws for r in w]) / N
    kr = 1 / N
    pg = pages()
    print(
        f"python {sys.version.split()[0]}; unsolved pages with >= {HEAD} runes {len(pg)}, runes {sum(len(x) for _, x in pg)}; "
        f"kappa in depth {kp:.4f}, random {kr:.4f}"
    )
    for label, cut in (("whole overlap", None), (f"first {HEAD} runes", HEAD)):
        for scope, keep in (("all page pairs", lambda a, b: True), ("pairs within a segment", lambda a, b: a == b)):
            h = k = 0
            for (sa, x), (sb, y) in combinations(pg, 2):
                if not keep(sa, sb):
                    continue
                m = min(len(x), len(y), cut or 10**9)
                h += int(np.sum(x[:m] == y[:m]))
                k += m
            z = (h - k * kr) / np.sqrt(k * kr * (1 - kr))
            ez = k * (kp - kr) / np.sqrt(k * kr * (1 - kr))
            print(
                f"   {label:16s} {scope:22s}: {h}/{k} coincidences, z {z:+.2f}; shared restarted key would give z about {ez:+.1f}"
            )

    # Exploratory follow-ups, chosen after the four tests above.
    within = [(x, y) for (a, x), (b, y) in combinations(pg, 2) if a == b]

    def rate(pairs, lo, hi, s):
        h = k = 0
        for x, y in pairs:
            for u, v in ((x, y), (y, x)) if s else ((x, y),):
                m = min(len(u), len(v) - s, hi)
                if m > lo:
                    h += int(np.sum(u[lo:m] == v[lo + s : m + s]))
                    k += m - lo
        return h / k

    def shifted(pairs, d):
        h = k = 0
        for x, y in pairs:
            for u, v in ((x, y), (y, x)):
                if len(v) >= HEAD + d:
                    h += int(np.sum(u[:HEAD] == v[d : d + HEAD]))
                    k += HEAD
        return h / k

    r = np.array([shifted(within, d) for d in range(1, 61)])
    print(
        f"within-segment head rate {rate(within, 0, HEAD, 0):.4f}; same pairs with page y shifted d = 1..60: "
        f"mean {r.mean():.4f}, sd {r.std():.4f}, max {r.max():.4f}"
    )
    print(
        "within-segment rate by 10-rune window: "
        + " ".join(f"{lo}:{rate(within, lo, lo + 10, 0):.4f}" for lo in range(0, 100, 10))
    )
    for lo, hi in ((0, HEAD), (HEAD, 150)):
        print(
            f"within-segment rate at relative offset s, runes {lo}-{hi}: "
            + " ".join(f"{s}:{rate(within, lo, hi, s):.4f}" for s in range(5))
        )


if __name__ == "__main__":
    sys.exit(main())
