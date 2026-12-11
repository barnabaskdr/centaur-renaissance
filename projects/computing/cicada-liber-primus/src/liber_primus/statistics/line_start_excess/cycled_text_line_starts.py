"""Roadmap #036: whether cycling a short text makes #034's plaintext line-start rate, how often the largest segment
first-rune excess reaches segment 15's under width-matched draws, and whether a line-number key explains segment 15.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.cycled_text_line_starts
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.line_start_excess import line_start_location as ai1
from liber_primus.statistics.line_start_excess import plaintext_line_start_signal as an
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

EXCERPT = 506
SETS = 50
MIN_WORDS = 20
SEGMENT = 15
PERMUTATIONS = 10_000


def lines() -> list[tuple[list[int], int, int]]:
    """Return #030's opening words with their segment and their line's index on the page."""
    out = []
    for s, page in t3.pages():
        if s not in lp.UNSOLVED:
            continue
        ls = [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", x) for x in page.split("/")]
        ls = [x for x in ls if any(c in lp.IDX for c in x)]
        for k, x in enumerate(ls):
            ws = [[lp.IDX[c] for c in w] for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            if x[-1] not in aa4.ENDS and sum(map(len, ws)) > max(af2.POSITIONS) and x[0] not in aa4.SEPARATORS:
                out.append((ws[0], s, k))
    return out


def shifted(first: np.ndarray, k: np.ndarray) -> float:
    """Return the largest IoC × 29 of (first − a·k) mod 29 over a in 1–28."""
    return float(max(af2.ioc(((first - a * k) % lp.N)[None, :])[0] for a in range(1, lp.N)))


def main() -> None:
    """Test cycled-text line starts, the segment 15 excess and a line-number key."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras = af3.paragraphs(pages=af1.pages())
    counts = [sum(len(x) for x in p) for p in paras]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    env = (gw, counts, limit, space)
    print(f"python {sys.version.split()[0]}; nulls {ai1.NULLS}; excerpt {EXCERPT} words; sets {SETS}")
    print("AO1 cycled excerpts, unenciphered, share above the 99th percentile:")
    rates = []
    for name, text in k1.texts().items():
        if len(text) < sum(counts):
            continue
        start = int(rng.integers(len(text) - EXCERPT + 1))
        r = an.sets(
            text=text[start : start + EXCERPT],
            n=SETS,
            cycle=True,
            family="plain",
            periods=(),
            match=an.width,
            env=env,
            rng=rng,
        )
        rates.append(float(np.mean(r[:, 0] > r[:, 2])))
        print(f"   {name}: {rates[-1]:.3f}")
    print(f"   median {np.median(rates):.3f} (uncycled median from AN3 to set beside it)")
    opening, rest = ai1.words()
    want = [w for w, _, _ in opening]
    seg = np.array([s for _, _, s in opening])
    edges = np.quantile([gw[w].sum() for w in want + rest], np.linspace(0, 1, 11)[1:-1])
    draws = np.array([w[0] for w in rest])[ai1.matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)]
    first = np.array([w[0] for w in want])
    kept = [s for s in lp.UNSOLVED if (seg == s).sum() >= MIN_WORDS]
    excess, null_max = {}, np.full(ai1.NULLS, -np.inf)
    for s in kept:
        null = af2.ioc(draws[:, seg == s])
        excess[s] = float(af2.ioc(first[seg == s][None, :])[0] - null.mean())
        null_max = np.maximum(null_max, null - null.mean())
    print(f"AO2 segments with {MIN_WORDS}+ opening words: " + ", ".join(f"{s} {excess[s]:+.3f}" for s in kept))
    p = float(np.mean(null_max >= excess[SEGMENT]))
    print(f"   largest null excess: mean {null_max.mean():+.3f}, 99th {np.percentile(null_max, 99):+.3f}")
    print(f"   share at or above segment {SEGMENT}'s {excess[SEGMENT]:+.3f}: {p:.4f}; survives the slice {p < 0.01}")
    rows = lines()
    if [w for w, _, _ in rows] != want:
        raise ValueError("AO3's opening words differ from AI's")
    print("AO3 line-number key, max over a of IoC((first − a·k) mod 29):")
    for label, mask in ((f"segment {SEGMENT}", seg == SEGMENT), ("all unsolved, descriptive", seg >= 0)):
        f = first[mask]
        k = np.array([k for _, _, k in rows])[mask]
        obs = shifted(first=f, k=k)
        null = np.array([shifted(first=f, k=rng.permutation(k)) for _ in range(PERMUTATIONS)])
        p = float(np.mean(null >= obs))
        print(f"   {label}: words {len(f)}; max IoC {obs:.3f}; null mean {null.mean():.3f}; p {p:.4f}; key {p < 0.01}")


if __name__ == "__main__":
    main()
