"""Round #338: spanning-word lengths against the within-line distribution weighted by L − 1, with the merged share m
fitted within each group (solved as calibration) by a line bootstrap, against the share #330's excess implies.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.size_biased_spanning
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.line_breaking.break_share_prediction import REPS, lines, x
from liber_primus.statistics.line_breaking.merged_break_layout import parse


def m(ls: list[dict]) -> float:
    """Return the merged share fitted from spanning and within-line word lengths."""
    sp = np.array([n for ln in ls for n, s in ln["w"] if s], dtype=float)
    wi = np.array([n for ln in ls for n, s in ln["w"] if not s], dtype=float)
    sb = float((wi * (wi - 1)).sum() / (wi - 1).sum())
    return float((sp.mean() - sb) / (2 * wi.mean() - sb))


def main() -> None:
    """Bootstrap the merged share for the unsolved and solved groups by lines."""
    rng = np.random.default_rng(338)
    out = {}
    for name, segs in (("unsolved", lp.UNSOLVED), ("solved", lp.SOLVED_PLAIN)):
        ls = [ln for i in segs for ln in parse(i=i)]
        boot = [m(ls=[ls[j] for j in rng.integers(0, len(ls), len(ls))]) for _ in range(REPS)]
        out[name] = (m(ls=ls), *np.quantile(boot, [0.005, 0.995]))
        sp = [n for ln in ls for n, s in ln["w"] if s]
        print(
            f"   {name}: spanning words {len(sp)}, mean {np.mean(sp):.3f}; m {out[name][0]:.3f} "
            f"(99% {out[name][1]:.3f} to {out[name][2]:.3f})"
        )
    cu = np.array([ln for i in lp.UNSOLVED for ln in lines(i=i)])
    cs = np.array([ln for i in lp.SOLVED_PLAIN for ln in lines(i=i)])
    t = cu.sum(axis=0)
    star = (x(cu) - x(cs)) * t[0] / t[1]
    cal = out["solved"][1] <= 0 <= out["solved"][2]
    _, lo, hi = out["unsolved"]
    print(f"python {sys.version.split()[0]}; m* {star:.3f}; calibration {cal}")
    print(f"#338 merges supported {cal and lo > 0}; merges excluded as the whole cause {cal and hi < star}")


if __name__ == "__main__":
    main()
