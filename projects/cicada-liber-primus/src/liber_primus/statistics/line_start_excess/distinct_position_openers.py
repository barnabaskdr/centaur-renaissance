"""Roadmap #038: #028.1 and the whole-word repeats under #035.1's fine match, pairing only words at distinct text
positions so that a word drawn twice is no coincidence, and the rune counts of the line openers.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.distinct_position_openers
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.line_start_excess import line_start_location as ai1
from liber_primus.statistics.line_start_excess import line_start_synthetic_pages as am
from liber_primus.statistics.line_start_excess import plaintext_line_start_signal as an
from liber_primus.statistics.line_start_excess import whole_word_openers as ap

SETS = 50
RATE = 0.05
OBSERVED_PAIRS = 350
SHORT = 3


def distinct_ioc(firsts: np.ndarray, *, idx: np.ndarray) -> np.ndarray:
    """Return each row's IoC × 29 over pairs of drawn words at distinct positions."""
    same = ap.pairs(idx)
    n = idx.shape[1]
    agree = ap.pairs(firsts[idx]) - same
    return agree / (n * (n - 1) // 2 - same) * lp.N


def main() -> None:
    """Rerun #028.1 and the whole-word repeats on distinct positions and count the opener runes."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras = af3.paragraphs(pages=af1.pages())
    counts = [sum(len(x) for x in p) for p in paras]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    print(f"python {sys.version.split()[0]}; nulls {ai1.NULLS}; sets {SETS} per text")
    print("AQ1 calibration, fine match at distinct positions, share above the 99th percentile:")
    above = []
    for name, text in k1.texts().items():
        if len(text) < sum(counts) or name == "solved Liber Primus":
            continue
        hits = []
        for _ in range(SETS):
            start = int(rng.integers(len(text) - sum(counts) + 1))
            want, rest = am.synthetic(
                plain=text[start : start + sum(counts)],
                counts=counts,
                family="plain",
                periods=(),
                gw=gw,
                limit=limit,
                space=space,
                rng=rng,
            )
            obs = an.score(want=want, rest=rest, idx=np.zeros((1, len(want)), int), level=99)[0]
            null = distinct_ioc(
                firsts=np.array([w[0] for w in rest]), idx=an.fine(want=want, rest=rest, gw=gw, rng=rng)
            )
            hits.append(obs > np.percentile(null, 99))
        above += hits
        print(f"   {name}: {np.mean(hits):.3f}")
    pooled = float(np.mean(above))
    print(f"   pooled over {len(above)} sets: {pooled:.3f}; calibrated {pooled <= RATE}")
    opening, rest = ai1.words()
    want = [w for w, _, _ in opening]
    idx = an.fine(want=want, rest=rest, gw=gw, rng=rng)
    if pooled <= RATE:
        obs = an.score(want=want, rest=rest, idx=np.zeros((1, len(want)), int), level=99)[0]
        null = distinct_ioc(firsts=np.array([w[0] for w in rest]), idx=idx)
        line = float(np.percentile(null, 99))
        print(f"   AG1: IoC {obs:.3f}; null mean {null.mean():.3f}, 99th {line:.3f}; survives {obs > line}")
    else:
        print("   not calibrated: AG1 is not rerun")
    ids: dict[tuple[int, ...], int] = {}
    want_ids = np.array([ids.setdefault(tuple(w), len(ids)) for w in want])
    rest_ids = np.array([ids.setdefault(tuple(w), len(ids)) for w in rest])
    obs = int(ap.pairs(want_ids[None, :])[0])
    if obs != OBSERVED_PAIRS:
        raise ValueError(f"opening-word pairs {obs}, not AP2's {OBSERVED_PAIRS}")
    null = ap.pairs(rest_ids[idx]) - ap.pairs(idx)
    p = float(np.mean(null >= obs))
    print(f"AQ2 identical opening-word pairs {obs}; null mean {null.mean():.1f}, 99th {np.percentile(null, 99):.0f}")
    print(f"   p {p:.4f}; beyond rune count and width {p < 0.01}")
    edges = np.quantile([gw[w].sum() for w in want + rest], np.linspace(0, 1, ai1.DECILES + 1)[1:-1])
    drawn = ai1.matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)
    size = np.array([len(w) for w in rest])
    print("AQ3 rune counts, descriptive:")
    for label, n in (
        ("opening words", np.array([len(w) for w in want])),
        ("width-matched draws", size[drawn].ravel()),
        ("all other words", size),
    ):
        print(f"   {label}: mean {n.mean():.2f}; share of 1-{SHORT} runes {np.mean(n <= SHORT):.3f}")


if __name__ == "__main__":
    main()
