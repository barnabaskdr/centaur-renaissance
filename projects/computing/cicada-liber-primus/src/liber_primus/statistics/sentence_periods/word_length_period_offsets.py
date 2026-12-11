"""Roadmap #061: word length at offsets around LP2's periods, at the place a word transposition would move each
sentence's final word, and by position within sentences of one length under a keyed order.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.word_length_period_offsets
"""

import sys
from collections import Counter

import numpy as np
from scipy.stats import kruskal, ttest_ind

from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh

OFFSETS = (-4, -3, -2, -1, 1, 2, 3)
SAMPLES = 200
SENTENCES = 168
SHIFT = 0.5
POWER = 0.8
ALPHA = 0.01
MIN_GROUP = 10


def at_offsets(runs: list[list[int]]) -> dict[int, tuple[float, float]]:
    """Return, per offset from each period, the mean length difference and its Welch p against the other words."""
    flat = np.array([w for r in runs for w in r], float)
    ends = np.cumsum([len(r) for r in runs]) - 1
    out = {}
    for o in OFFSETS:
        idx = ends + o + (1 if o < 0 else 0)
        idx = idx[(idx >= 0) & (idx < len(flat))]
        mask = np.zeros(len(flat), bool)
        mask[idx] = True
        out[o] = (float(flat[mask].mean() - flat[~mask].mean()), float(ttest_ind(flat[mask], flat[~mask]).pvalue))
    return out


def moved(runs: list[list[int]], late: bool) -> list[list[int]]:
    """Return the runs with every period moved one word late or early, keeping the word sequence."""
    flat = [w for r in runs for w in r]
    ends = list(np.cumsum([len(r) for r in runs]) - 1 + (1 if late else -1))
    out, start = [], 0
    for e in ends:
        e = min(max(e, start), len(flat) - 1)
        out.append(flat[start : e + 1])
        start = e + 1
    return [r for r in out if r]


def offsets(lp2, own, eng, rng) -> None:
    """Print the word-length difference at each offset around the period."""
    level = ALPHA / len(OFFSETS)
    print(f"BN1 length difference by offset from the period (-1 is the word before); threshold {level:.4f}")
    for name, rs in (("LP2", lp2), ("3301's own prose", own), ("P&P", eng)):
        res = at_offsets(rs)
        print(f"   {name}: " + ", ".join(f"{o:+d} {d:+.2f} (p {p:.2g})" for o, (d, p) in res.items()))
    power = {}
    for late, o in ((True, -2), (False, 1)):
        hits = 0
        for _ in range(SAMPLES):
            pick = [eng[i] for i in rng.choice(len(eng), size=SENTENCES, replace=False)]
            d, p = at_offsets(moved(pick, late=late))[o]
            hits += d >= SHIFT and p < level
        power[o] = hits / SAMPLES
        print(f"   power, periods one word {'late' if late else 'early'} (long word at {o:+d}): {power[o]:.2f}")
    res = at_offsets(lp2)
    found = [o for o, (d, p) in res.items() if o != -1 and d >= SHIFT and p < level]
    excluded = all(not (res[o][0] >= SHIFT and res[o][1] < level) for o in (-2, 1)) and min(power.values()) >= POWER
    print(f"   offset placement supported {found or False}; one-word offset excluded {excluded}")


def transpose(r: list[int], *, order: str) -> list[int]:
    """Return a sentence's items under the order."""
    h = len(r) // 2
    if order == "rotation by one":
        return r[1:] + r[:1]
    if order == "rotation by half":
        return r[h:] + r[:h]
    return r[0::2] + r[1::2]


def land_test(runs: list[list[int]], *, order: str, apply: bool) -> tuple[float, float]:
    """Return the length where a transposition lands the final word, against other words."""
    at, rest = [], []
    for r in runs:
        if len(r) < bj.MIN_RUN:
            continue
        r = transpose(r, order=order) if apply else r
        k = transpose(list(range(len(r))), order=order).index(len(r) - 1)
        at.append(r[k])
        rest += r[:k] + r[k + 1 :]
    return float(np.mean(at) - np.mean(rest)), float(ttest_ind(at, rest).pvalue)


def transpositions(lp2, *, eng, rng) -> None:
    """Test the lengths where each word transposition order lands the final word."""
    orders = ("rotation by one", "rotation by half", "columnar width 2")
    level = ALPHA / len(orders)
    print(f"BN2 length where each order lands the final word; threshold {level:.4f}")
    for order in orders:
        hits = 0
        for _ in range(SAMPLES):
            pick = [eng[i] for i in rng.choice(len(eng), size=SENTENCES, replace=False)]
            d, p = land_test(pick, order=order, apply=True)
            hits += d >= SHIFT and p < level
        d, p = land_test(lp2, order=order, apply=False)
        print(
            f"   {order}: LP2 {d:+.2f} (p {p:.3f}); power {hits / SAMPLES:.2f}; supported {d >= SHIFT and p < level}; "
            f"excluded {p >= ALPHA and hits / SAMPLES >= POWER}"
        )


def keyed(lp2, eng, rng) -> None:
    """Test word length by position within sentences of one length under a keyed order."""
    groups = {n: [r for r in lp2 if len(r) == n] for n, c in Counter(map(len, lp2)).items() if c >= MIN_GROUP}
    groups = {n: g for n, g in groups.items() if n >= 2}
    level = ALPHA / max(len(groups), 1)
    print(f"BN3 LP2 sentence lengths with {MIN_GROUP}+ runs: {sorted(groups)}; threshold {level:.4f}")
    pool = {n: [r for r in eng if len(r) == n] for n in groups}
    hits = 0
    for _ in range(SAMPLES):
        found = False
        for n, g in groups.items():
            perm = rng.permutation(n)
            pick = [pool[n][i] for i in rng.choice(len(pool[n]), size=len(g), replace=False)]
            found |= kruskal(*np.array([[r[j] for j in perm] for r in pick]).T).pvalue < level
        hits += found
    real = {n: float(kruskal(*np.array(g).T).pvalue) for n, g in groups.items()}
    print("   LP2: " + ", ".join(f"{n} words ({len(groups[n])}) p {p:.3f}" for n, p in sorted(real.items())))
    supported = any(p < level for p in real.values())
    excluded = not supported and hits / SAMPLES >= POWER
    print(f"   power {hits / SAMPLES:.2f}; keyed order supported {supported}; excluded {excluded}")


def main() -> None:
    """Run the offset, transposition and keyed-order tests."""
    rng = np.random.default_rng(3301)
    lp2, eng = bj.runs(segs=lp.UNSOLVED), bj.english()
    own = bj.runs(segs=[i for i in bh.LP1 if i != bh.KOAN])
    print(f"python {sys.version.split()[0]}; runs LP2 {len(lp2)}, 3301 {len(own)}, P&P {len(eng)}")
    offsets(lp2=lp2, own=own, eng=eng, rng=rng)
    transpositions(lp2=lp2, eng=eng, rng=rng)
    keyed(lp2=lp2, eng=eng, rng=rng)


if __name__ == "__main__":
    main()
