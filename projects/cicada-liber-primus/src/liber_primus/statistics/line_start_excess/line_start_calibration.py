"""Roadmap #033: #030's line-start test on the solved sections enciphered with known keys (segments 1, 5 and 16) as a
calibration, and the mirror test at line ends on the unsolved pages, each against width-matched words.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.line_start_calibration
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.line_start_excess import line_start_location as ai1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

KNOWN_KEYS = (1, 5, 16)


def words(segments: tuple[int, ...] | list[int], end: bool) -> tuple[list[list[int]], list[list[int]]]:
    """Return the words opening (or ending) full lines in the segments, and every other word there."""
    target, rest = [], []
    for s, page in t3.pages():
        if s not in segments:
            continue
        for x in [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", y) for y in page.split("/")]:
            ws = [[lp.IDX[c] for c in w] for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            if not ws:
                continue
            full = x[-1] not in aa4.ENDS and sum(map(len, ws)) > max(af2.POSITIONS)
            if end and full and x[-1] in lp.IDX:
                target.append(ws[-1])
                rest += ws[:-1]
            elif not end and full and x[0] not in aa4.SEPARATORS:
                target.append(ws[0])
                rest += ws[1:]
            else:
                rest += ws
    return target, rest


def test(label: str, target: list[list[int]], rest: list[list[int]], pick: int, level: float, gw, rng) -> None:
    """Test the IoC of a position of the words against width-matched draws."""
    edges = np.quantile([gw[w].sum() for w in target + rest], np.linspace(0, 1, ai1.DECILES + 1)[1:-1])
    obs = af2.ioc(np.array([[w[pick] for w in target]]))[0]
    runes = np.array([w[pick] for w in rest])
    null = af2.ioc(runes[ai1.matched(want=target, rest=rest, edges=edges, gw=gw, rng=rng)])
    line = float(np.percentile(null, level))
    print(
        f"{label}: words {len(target)}, others {len(rest)}; IoC {obs:.3f}; null mean {null.mean():.3f}, {level}th {line:.3f}"
    )
    print(f"   above {obs > line}")


def main() -> None:
    """Calibrate on the known-key segments and mirror the test at line ends of the unsolved pages."""
    rng = np.random.default_rng(3301)
    gw = ae2.widths()
    print(f"python {sys.version.split()[0]}; nulls {ai1.NULLS}; known-key segments {KNOWN_KEYS}")
    target, rest = words(segments=KNOWN_KEYS, end=False)
    test(label="AL1 known-key line starts", target=target, rest=rest, pick=0, level=95, gw=gw, rng=rng)
    target, rest = words(segments=lp.UNSOLVED, end=True)
    test(label="AL2 unsolved line ends", target=target, rest=rest, pick=-1, level=99, gw=gw, rng=rng)


if __name__ == "__main__":
    main()
