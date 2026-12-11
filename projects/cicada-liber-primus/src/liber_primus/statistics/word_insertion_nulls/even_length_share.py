"""Round #340: the even-length share of words, unsolved minus solved, with a line bootstrap, against a plant in which
half of the solved odd-length words are padded by one rune.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.even_length_share
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.line_breaking.break_share_prediction import REPS
from liber_primus.statistics.line_breaking.merged_break_layout import parse


def even(ls: list[dict]) -> float:
    """Return the share of even-length words."""
    ns = [n for ln in ls for n, _ in ln["w"]]
    return float(np.mean([n % 2 == 0 for n in ns]))


def pad(ls: list[dict], rng: np.random.Generator) -> list[dict]:
    """Return the lines with half of the odd-length words padded by one rune."""
    return [{"w": [(n + (n % 2 == 1 and rng.random() < 0.5), s) for n, s in ln["w"]]} for ln in ls]


def main() -> None:
    """Bootstrap the even-length share difference against the padded plant."""
    rng = np.random.default_rng(340)
    un = [ln for i in lp.UNSOLVED for ln in parse(i=i)]
    so = [ln for i in lp.SOLVED_PLAIN for ln in parse(i=i)]
    d, dp = even(ls=un) - even(ls=so), even(ls=pad(ls=so, rng=rng)) - even(ls=so)
    boot = []
    for _ in range(REPS):
        bu = [un[j] for j in rng.integers(0, len(un), len(un))]
        bs = [so[j] for j in rng.integers(0, len(so), len(so))]
        boot.append(even(ls=bu) - even(ls=bs))
    lo, hi = np.quantile(boot, [0.005, 0.995])
    print(f"python {sys.version.split()[0]}; even share unsolved {even(ls=un):.3f}, solved {even(ls=so):.3f}")
    print(f"#340 D {d:.3f} (99% {lo:.3f} to {hi:.3f}); D plant {dp:.3f}; supported {lo > 0}; excluded {hi < dp / 2}")


if __name__ == "__main__":
    main()
