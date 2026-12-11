"""Round #220: the doublet rate over adjacent rune pairs separated by a numeral or other non-rune, non-separator mark,
against all other adjacent pairs, as a one-sided Fisher exact test with its power at the 1/29 chance rate.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.doublets_across_marks
"""

import sys

from scipy import stats

from liber_primus.core import gematria as lp

SEPARATORS = set("-./%&$§\"',;:\n ")
LEVEL = 0.01


def pairs() -> tuple[int, int, int, int]:
    """Return doublets and pairs beside a mark, then doublets and pairs elsewhere, over the unsolved segments."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :].split("$")
    dm = nm = do = no = 0
    for i in lp.UNSOLVED:
        prev, marked = None, False
        for ch in body[i]:
            if ch in lp.IDX:
                if prev is not None:
                    d = lp.IDX[ch] == prev
                    if marked:
                        dm, nm = dm + d, nm + 1
                    else:
                        do, no = do + d, no + 1
                prev, marked = lp.IDX[ch], False
            elif ch not in SEPARATORS:
                marked = True
    return dm, nm, do, no


def main() -> None:
    """Run the one-sided Fisher test of doublets beside marks and report its power."""
    dm, nm, do, no = pairs()
    print(f"python {sys.version.split()[0]}; pairs beside a mark {nm}; other pairs {no}, doublets {do} ({do / no:.4f})")
    hits = [
        x for x in range(nm + 1) if stats.fisher_exact([[x, nm - x], [do, no - do]], alternative="greater")[1] < LEVEL
    ]
    power = float(stats.binom(n=nm, p=1 / lp.N).sf(hits[0] - 1)) if hits else 0.0
    print(
        f"power: p < {LEVEL} at {hits[0] if hits else 'no'} or more doublets beside a mark; power at 1/29 {power:.3f}"
    )
    p = float(stats.fisher_exact([[dm, nm - dm], [do, no - do]], alternative="greater")[1])
    print(f"observed: {dm} doublets beside a mark of {nm} ({dm / max(nm, 1):.4f}); Fisher p {p:.4g}")
    verdict = "kept" if p < LEVEL else "excluded" if power >= 0.8 else "no power: untestable on these pages"
    print(f"survivors beside numerals and marks: {verdict}")


if __name__ == "__main__":
    main()
