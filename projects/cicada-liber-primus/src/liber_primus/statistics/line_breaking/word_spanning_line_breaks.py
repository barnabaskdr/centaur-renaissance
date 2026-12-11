"""Round #328: mean length of words spanning an unmarked line or page break minus words inside a line, unsolved against
solved, with a line bootstrap, and the share of breaks that fall inside a word.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.word_spanning_line_breaks
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback.running_sum_totient_key import TEXTS

BREAKS, REPS = "/%", 2000


def words(i: int) -> tuple[list[tuple[int, bool, int]], int, int]:
    """Return a segment words with line spans and the breaks inside words."""
    out, n, spans, line, start, inside, breaks = [], 0, False, 0, 0, 0, 0
    for ch in TEXTS[i].replace("\n", ""):
        if ch in lp.IDX:
            if not n:
                start = line
            n += 1
        elif ch in BREAKS:
            breaks += 1
            line += 1
            if n:
                spans, inside = True, inside + 1
        else:
            if n:
                out.append((n, spans, start))
            n, spans = 0, False
    if n:
        out.append((n, spans, start))
    return out, inside, breaks


def group(segs: list[int]) -> tuple[list[list[tuple[int, bool]]], int, int]:
    """Pool the words per line over a group of segments."""
    lines, inside, breaks = {}, 0, 0
    for i in segs:
        ws, a, b = words(i=i)
        inside, breaks = inside + a, breaks + b
        for n, s, ln in ws:
            lines.setdefault((i, ln), []).append((n, s))
    return list(lines.values()), inside, breaks


def excess(lines: list[list[tuple[int, bool]]]) -> float:
    """Return the mean length of spanning words minus words inside a line."""
    ws = [w for ln in lines for w in ln]
    a = [n for n, s in ws if s]
    b = [n for n, s in ws if not s]
    return float(np.mean(a) - np.mean(b)) if a and b else float("nan")


def main() -> None:
    """Compare unsolved with solved by line bootstrap and print the share of in-word breaks."""
    rng = np.random.default_rng(328)
    un, ui, ub = group(segs=list(lp.UNSOLVED))
    so, si, sb = group(segs=list(lp.SOLVED_PLAIN))
    eu, es = excess(lines=un), excess(lines=so)
    boot = []
    for _ in range(REPS):
        bu = [un[j] for j in rng.integers(0, len(un), len(un))]
        bs = [so[j] for j in rng.integers(0, len(so), len(so))]
        boot.append(excess(lines=bu) - excess(lines=bs))
    lo, hi = np.nanquantile(boot, [0.005, 0.995])
    print(f"python {sys.version.split()[0]}")
    print(f"   unsolved: breaks {ub}, inside a word {ui} ({ui / ub:.3f}); E {eu:.3f}")
    print(f"   solved: breaks {sb}, inside a word {si} ({si / sb:.3f}); E {es:.3f}")
    print(f"#328 D {eu - es:.3f} (99% {lo:.3f} to {hi:.3f}); supported {lo > 0}; excluded {hi < 0.5}")


if __name__ == "__main__":
    main()
