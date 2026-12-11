"""Roadmap #064: LP2's word lengths against English without its short words and against Latin, the short-word signature
per unsolved segment with leave-one-out, and word-length dependence at lags up to five.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.short_word_references
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods import doublets_at_sentence_ends as be
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh
from liber_primus.statistics.word_length_english import neighbour_word_lengths as bp

BLOCKS = 200
SHUFFLES = 2_000
ALPHA = 0.01
CARRIED = 0.21
LAGS = (1, 2, 3, 4, 5)
AFTER = (2, 3)


def lengths(text: str, drop) -> np.ndarray:
    """Return the rune lengths of the text's words, skipping words whose upper-case letters satisfy drop."""
    return np.array(
        [len(w) for w in e6.words(" ".join(t for t in re.findall(r"[A-Za-z]+", text) if not drop(t.upper())))]
    )


def chi_df(x: np.ndarray, *, dist: np.ndarray) -> float:
    """Return the chi-square per degree of freedom against a reference law."""
    obs = bp.counts(x)
    exp = dist / dist.sum() * obs.sum()
    m = exp > 0
    return float(((obs[m] - exp[m]) ** 2 / exp[m]).sum() / (m.sum() - 1))


def references(lp2, *, rng) -> None:
    """Compare LP2 lengths with English without short words and with Latin."""
    pp = e6.body("pg1342.txt")
    latin = e6.body("pg218.txt")
    rows = {
        "P&P as written": lengths(pp, lambda t: False),
        "P&P without THE": lengths(pp, lambda t: t == "THE"),
        "P&P without THE, A, AN": lengths(pp, lambda t: t in ("THE", "A", "AN")),
        "P&P without 1-2 letter words": lengths(pp, lambda t: len(t) <= 2),
        "Caesar (Latin)": lengths(latin[latin.index("GALLIA est") :], lambda t: False),
    }
    x = np.array([w for r in lp2 for w in r])
    print(
        f"BQ1 LP2 words {len(x)}, mean {x.mean():.2f}; chi/df against each reference and its blocks' 95th percentile:"
    )
    for name, ref in rows.items():
        dist = bp.counts(ref)
        starts = rng.integers(0, len(ref) - len(x), size=BLOCKS)
        top = float(np.percentile([chi_df(ref[s : s + len(x)], dist=dist) for s in starts], 95))
        real = chi_df(x, dist=dist)
        two = (bp.counts(x)[1] - dist[1] / dist.sum() * len(x)) / np.sqrt(dist[1] / dist.sum() * len(x))
        print(
            f"   {name}: words {len(ref)}, mean {ref.mean():.2f}; LP2 {real:.1f} (<= {top:.1f}) fits {real <= top}; "
            f"two-rune residual {two:+.1f}"
        )


def per_segment(texts: list[str]) -> None:
    """Print the short-word signature per unsolved segment with leave-one-out."""
    keep = [i for i in lp.UNSOLVED if sum(len(w) for w, _, _ in bh.words(seg=texts[i])) > be.MIN_RUNES]
    level = ALPHA / len(keep)
    rows = {i: bj.runs(segs=[i]) for i in keep}
    rows = {i: r for i, r in rows.items() if any(len(x) > 1 for x in r)}
    print(f"BQ2 length after a short word per segment; threshold {level:.4f}")
    present = []
    for i, r in rows.items():
        d, p = bp.after_short(r)
        present += [i] if p < level and d > 0 else []
        print(f"   segment {i}: runs {len(r)}; {d:+.3f} (p {p:.3f})")
    drops = {i: bp.after_short([x for j, r in rows.items() if j != i for x in r])[0] for i in rows}
    print("   pooled with one segment dropped: " + ", ".join(f"{i} {d:+.3f}" for i, d in drops.items()))
    print(f"   present in {present or 'none'}; carried by a few {max(drops.values()) >= CARRIED}")


def lagged(x: np.ndarray) -> list[float]:
    """Return the correlation at each lag, then the length k words after a short word minus the mean, for each k."""
    out = [float(np.corrcoef(x[:-k], x[k:])[0, 1]) for k in LAGS]
    return out + [float(x[k:][x[:-k] <= bp.SHORT].mean() - x.mean()) for k in AFTER]


def lags(lp2, eng, rng) -> None:
    """Test word-length dependence at lags up to five."""
    x = np.array([w for r in lp2 for w in r], float)
    flat = np.array([w for r in eng for w in r], float)
    s = int(rng.integers(0, len(flat) - len(x)))
    ref = lagged(flat[s : s + len(x)])
    obs = np.array(lagged(x))
    null = np.array([lagged(rng.permutation(x)) for _ in range(SHUFFLES)])
    p = np.mean(np.abs(null - null.mean(axis=0)) >= np.abs(obs - null.mean(axis=0)), axis=0)
    level = ALPHA / len(obs)
    names = [f"lag {k}" for k in LAGS] + [f"{k} after a short word" for k in AFTER]
    print(f"BQ3 LP2 word-length dependence against {SHUFFLES} shuffles; threshold {level:.4f}")
    for n, o, q, r in zip(names, obs, p, ref, strict=True):
        print(f"   {n}: LP2 {o:+.3f} (p {q:.4f}); P&P block {r:+.3f}")
    print(f"   LP2 lengths depend on neighbours {bool(np.any(p < level))}")


def main() -> None:
    """Run the reference, per-segment and lag tests."""
    rng = np.random.default_rng(3301)
    lp2, eng = bj.runs(segs=lp.UNSOLVED), bj.english()
    print(f"python {sys.version.split()[0]}; blocks {BLOCKS}, shuffles {SHUFFLES}")
    references(lp2=lp2, rng=rng)
    per_segment(texts=be.texts())
    lags(lp2=lp2, eng=eng, rng=rng)


if __name__ == "__main__":
    main()
