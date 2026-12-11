"""Roadmap #015.30: whether segment 13's high-IoC column at period 39 recurs in the other unsolved segments, which did
not take part in choosing the period. Each segment's best period-39 column IoC is compared with rune shuffles.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.period_thirty_nine_recurrence
"""

import math
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.community_hypotheses import cheapest_untested_claims as t22

PERIOD = 39
SHUFFLES = 1000


def best_col(c: np.ndarray) -> float:
    """Return the highest column IoC of a segment at period 39."""
    return max(lp.ioc(c[j::PERIOD]) for j in range(PERIOD))


def main() -> None:
    """Compare each segment other than 13 with rune shuffles and combine by Fisher."""
    rng = np.random.default_rng(39)
    print(
        f"python {sys.version.split()[0]}; period {PERIOD}; shuffles {SHUFFLES}; Fisher over the segments other than 13"
    )
    stat = 0.0
    segs = {s: ws for s, ws in t22.seg_words().items() if s != 13}
    for s, ws in segs.items():
        c = t22.seg_stream(ws)
        obs = best_col(c)
        null = np.array([best_col(rng.permutation(c)) for _ in range(SHUFFLES)])
        p = ((null >= obs).sum() + 1) / (SHUFFLES + 1)
        stat += -2 * math.log(p)
        print(f"   segment {s}: best column IoC {obs:.3f} against {null.mean():.3f}; p {p:.3f}")
    k = len(segs)
    combined = math.exp(-stat / 2) * sum((stat / 2) ** i / math.factorial(i) for i in range(k))
    print(f"T30 Fisher chi-square {stat:.2f} on {2 * k} df; combined p {combined:.4f}; real {combined < 0.05}")


if __name__ == "__main__":
    main()
