"""Round #330: the share of line and page breaks with runes on both sides, minus the share the words' own lengths
predict (Σ(L − 1) / Σ L), unsolved against solved, with a line bootstrap and a planted quarter of merged breaks.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.break_share_prediction
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback.running_sum_totient_key import TEXTS

BREAKS, REPS, PLANT = "/%", 2000, 0.25


def lines(i: int) -> list[list[int]]:
    """Return per-line counts of breaks, runes and words for a segment."""
    text = TEXTS[i].replace("\n", "")
    # Per line: breaks at its end, breaks inside a word, breaks between words, runes, words started on it.
    out, cur, n = [], [0, 0, 0, 0, 0], 0
    for j, ch in enumerate(text):
        if ch in lp.IDX:
            cur[4] += not n
            cur[3] += 1
            n += 1
        elif ch in BREAKS:
            after = text[j + 1 :].lstrip(BREAKS)[:1]
            rune_after = bool(after) and after in lp.IDX
            cur[0] += 1
            cur[1] += bool(n) and rune_after
            cur[2] += not n and rune_after
            out.append(cur)
            cur = [0, 0, 0, 0, 0]
        else:
            n = 0
    out.append(cur)
    return out


def x(ls: list[list[int]] | np.ndarray) -> float:
    """Return the break share minus the share the word lengths predict."""
    s = np.sum(ls, axis=0)
    return float(s[1] / s[0] - (s[3] - s[4]) / s[3])


def plant(ls: list[list[int]], rng: np.random.Generator) -> np.ndarray:
    """Merge a planted quarter of between-word breaks into words."""
    a = np.array(ls)
    merged = rng.binomial(a[:, 2], PLANT)
    a[:, 1] += merged
    a[:, 2] -= merged
    a[:, 4] -= merged
    return a


def test(un: np.ndarray, so: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Return the unsolved minus solved difference with its line bootstrap interval."""
    boot = [x(un[rng.integers(0, len(un), len(un))]) - x(so[rng.integers(0, len(so), len(so))]) for _ in range(REPS)]
    lo, hi = np.quantile(boot, [0.005, 0.995])
    return x(un) - x(so), float(lo), float(hi)


def main() -> None:
    """Compare unsolved with solved and the planted merge."""
    rng = np.random.default_rng(330)
    un = np.array([ln for i in lp.UNSOLVED for ln in lines(i=i)])
    so = np.array([ln for i in lp.SOLVED_PLAIN for ln in lines(i=i)])
    print(f"python {sys.version.split()[0]}")
    for name, g in (("unsolved", un), ("solved", so)):
        s = g.sum(axis=0)
        bx = [x(g[rng.integers(0, len(g), len(g))]) for _ in range(REPS)]
        lo, hi = np.quantile(bx, [0.005, 0.995])
        print(
            f"   {name}: breaks {s[0]}, inside {s[1]} ({s[1] / s[0]:.3f}), between words {s[2]}; expected "
            f"{(s[3] - s[4]) / s[3]:.3f}; X {x(g):.3f} (99% {lo:.3f} to {hi:.3f})"
        )
    d, lo, hi = test(un=un, so=so, rng=rng)
    pd, plo, phi = test(un=plant(ls=un.tolist(), rng=rng), so=so, rng=rng)
    print(f"   plant ({PLANT:.0%} of between-word breaks merged): D {pd:.3f} (99% {plo:.3f} to {phi:.3f})")
    print(f"#330 D {d:.3f} (99% {lo:.3f} to {hi:.3f}); supported {lo > 0}; excluded {plo > 0 and hi < pd}")


if __name__ == "__main__":
    main()
