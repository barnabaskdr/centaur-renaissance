"""Roadmap #058: word-length order per segment, LP2's word-length distribution, the spread of per-run mean word length
against shuffles across runs, and doublets at LP2's word joins.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.word_length_run_order
"""

import sys

import numpy as np
from scipy.stats import binom

from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods import doublets_at_sentence_ends as be
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh

SHUFFLES = 1_000
TOP = 11
MIN_RUN = 3
ALPHA = 0.01


def per_segment(rng) -> None:
    """Print the lag-1 word-length correlation per segment."""
    texts = be.texts()
    keep = [i for i in lp.UNSOLVED if sum(len(w) for w, _, _ in bh.words(seg=texts[i])) > be.MIN_RUNES]
    print(f"BK1 lag-1 word-length correlation per segment; threshold {ALPHA / len(keep):.5f}")
    for label, segs, level in (("LP2", keep, ALPHA / len(keep)), ("LP1", bh.LP1, ALPHA)):
        for i in segs:
            x = np.array([len(w) for w, _, _ in bh.words(seg=texts[i])], float)
            if len(x) < 10:
                continue
            obs = bj.lag1(x)
            null = np.array([bj.lag1(rng.permutation(x)) for _ in range(SHUFFLES)])
            p = float(np.mean(np.abs(null - null.mean()) >= abs(obs - null.mean())))
            flag = " English structure" if label == "LP2" and p < level and obs < null.mean() else ""
            print(f"   {label} segment {i}: words {len(x)}; {obs:+.3f} (null sd {null.std():.3f}); p {p:.4f}{flag}")


def distribution(lp2, *, lp1, eng) -> None:
    """Test the LP2 word-length distribution and the spread of per-run means."""

    def counts(x: np.ndarray) -> np.ndarray:
        return np.bincount(np.minimum(x, TOP), minlength=TOP + 1)[1:].astype(float)

    x2 = np.array([w for r in lp2 for w in r])
    obs = counts(x2)
    p = 1 / x2.mean()
    geo = np.array([(1 - p) ** (k - 1) * p for k in range(1, TOP)] + [(1 - p) ** (TOP - 1)])
    print(f"BK2 LP2 words {len(x2)}; mean {x2.mean():.2f}; chi-square over df against:")
    for name, ref in (
        ("Pride and Prejudice", counts(np.array([w for r in eng for w in r]))),
        ("LP1", counts(np.array([w for r in lp1 for w in r]))),
        ("geometric", geo),
    ):
        exp = ref / ref.sum() * obs.sum()
        m = exp > 0
        print(f"   {name}: {((obs[m] - exp[m]) ** 2 / exp[m]).sum() / (m.sum() - 1):.1f}")


def spread(rs: list[list[int]], rng) -> tuple[float, float, float]:
    """Return the variance of per-run mean word length, its shuffle-null mean and the upper-tail p."""
    rs = [r for r in rs if len(r) >= MIN_RUN]
    sizes = np.cumsum([len(r) for r in rs])[:-1]
    flat = np.array([w for r in rs for w in r], float)
    obs = float(np.var([np.mean(r) for r in rs]))
    null = np.array([np.var([c.mean() for c in np.split(rng.permutation(flat), sizes)]) for _ in range(SHUFFLES)])
    return obs, float(null.mean()), float((1 + np.sum(null >= obs)) / (SHUFFLES + 1))


def joins() -> None:
    """Test the doublet rate at LP2 word joins."""
    segs = lp.segments()
    pairs = [(a[-1], b[0]) for i in lp.UNSOLVED for a, b in zip(segs[i][0], segs[i][0][1:], strict=False)]
    n, k = len(pairs), sum(a == b for a, b in pairs)
    p = float(binom.cdf(k, n, 1 / lp.N))
    print(f"BK4 word joins {n}; doublets {k} (rate {k / n:.4f}); {n / lp.N:.1f} expected at 1/29; lower-tail p {p:.2g}")
    print(f"   words moved after enciphering excluded {p < ALPHA}")


def main() -> None:
    """Run the per-segment, distribution and join tests."""
    rng = np.random.default_rng(3301)
    lp2, lp1, eng = bj.runs(segs=lp.UNSOLVED), bj.runs(segs=bh.LP1), bj.english()
    print(f"python {sys.version.split()[0]}; shuffles {SHUFFLES}")
    per_segment(rng=rng)
    distribution(lp2=lp2, lp1=lp1, eng=eng)
    print(f"BK3 variance of per-run mean word length (runs of {MIN_RUN}+), against shuffles across runs:")
    res = {}
    for name, rs in (("LP2", lp2), ("LP1", lp1), ("Pride and Prejudice", eng)):
        res[name] = spread(rs=rs, rng=rng)
        print(f"   {name}: {res[name][0]:.3f} against {res[name][1]:.3f}; p {res[name][2]:.4f}")
    ref = res["Pride and Prejudice"][2] < ALPHA
    kept, lost = res["LP2"][2] < ALPHA and ref, res["LP2"][2] >= ALPHA and ref
    print(f"   LP2 keeps run-level spread {kept}; lost across runs {lost}")
    joins()


if __name__ == "__main__":
    main()
