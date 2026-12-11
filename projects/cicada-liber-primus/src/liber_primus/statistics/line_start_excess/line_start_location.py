"""Roadmap #030: where the line-start excess sits (page openings, after ENDS, other lines), whether it reaches past the
first rune, and whether it replicates on segments 7-11 and 12-15, each against width-matched words.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.line_start_location
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

NULLS = 10_000
DECILES = 10
HALVES = {"7-11": range(7, 12), "12-15": range(12, 16)}


def words() -> tuple[list[tuple[list[int], str, int]], list[list[int]]]:
    """Return #028.1's opening words with their group and segment, and every word that does not open a line."""
    opening, rest = [], []
    for s, page in t3.pages():
        if s not in lp.UNSOLVED:
            continue
        ls = [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", x) for x in page.split("/")]
        ls = [x for x in ls if any(c in lp.IDX for c in x)]
        for k, x in enumerate(ls):
            ws = [[lp.IDX[c] for c in w] for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            if x[-1] not in aa4.ENDS and sum(map(len, ws)) > max(af2.POSITIONS) and x[0] not in aa4.SEPARATORS:
                group = "page" if k == 0 else "after end" if ls[k - 1][-1] in aa4.ENDS else "other"
                opening.append((ws[0], group, s))
                rest += ws[1:]
            else:
                rest += ws
    return opening, rest


def matched(want: list[list[int]], rest: list[list[int]], edges: np.ndarray, gw: np.ndarray, rng) -> np.ndarray:
    """Return NULLS rows of word indices into rest, each matched to a wanted word by ink-width decile."""
    bins = np.digitize([gw[w].sum() for w in rest], edges)
    pool = {b: np.flatnonzero(bins == b) for b in range(DECILES)}
    out = np.empty((NULLS, len(want)), int)
    for j, b in enumerate(np.digitize([gw[w].sum() for w in want], edges)):
        out[:, j] = pool[b][rng.integers(len(pool[b]), size=NULLS)]
    return out


def first_test(
    label: str, *, want: list[list[int]], rest: list[list[int]], edges, gw: np.ndarray, rng, level: float
) -> None:
    """Test the first-rune IoC of a word set against width-matched words."""
    obs = af2.ioc(np.array([[w[0] for w in want]]))[0]
    firsts = np.array([w[0] for w in rest])
    null = af2.ioc(firsts[matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)])
    line = float(np.quantile(null, level))
    print(
        f"   {label}: words {len(want)}; IoC {obs:.3f}; null mean {null.mean():.3f}, line {line:.3f}; above {obs > line}"
    )


def main() -> None:
    """Locate the excess at page openings, after ENDS and elsewhere; replicate on segments 7-11, 12-15."""
    rng = np.random.default_rng(3301)
    gw = ae2.widths()
    opening, rest = words()
    edges = np.quantile([gw[w].sum() for w, _, _ in opening] + [gw[w].sum() for w in rest], np.linspace(0, 1, 11)[1:-1])
    print(f"python {sys.version.split()[0]}; opening words {len(opening)}; other words {len(rest)}; nulls {NULLS}")
    print("AI1 groups, line at the 1 - 0.01/3 quantile:")
    for g in ("page", "after end", "other"):
        first_test(
            label=g,
            want=[w for w, gg, _ in opening if gg == g],
            rest=rest,
            edges=edges,
            gw=gw,
            rng=rng,
            level=1 - 0.01 / 3,
        )
    want = [w for w, _, _ in opening]
    idx = matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)
    obs = af2.ioc(np.array([[r for w in want for r in w[1:4]]]))[0]
    tails = [np.array(w[1:4]) for w in rest]
    null = np.array([af2.ioc(np.concatenate([tails[i] for i in row])[None, :])[0] for row in idx])
    line = float(np.percentile(null, 99))
    print(f"AI2 positions 1-3 of opening words: IoC {obs:.3f}; null mean {null.mean():.3f}, 99th percentile {line:.3f}")
    print(f"   unusual beyond the first rune {obs > line}")
    print("AI3 halves, line at the 95th percentile:")
    for name, segs in HALVES.items():
        first_test(
            label=name, want=[w for w, _, s in opening if s in segs], rest=rest, edges=edges, gw=gw, rng=rng, level=0.95
        )


if __name__ == "__main__":
    main()
