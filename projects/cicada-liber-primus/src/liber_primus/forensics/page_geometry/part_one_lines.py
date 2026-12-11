"""Roadmap #048: how far part 1's transcription lines match its drawn lines, which transcription line sets part 1's
single measure, and the line pitch of each part-1 page.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.page_geometry.part_one_lines
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.page_geometry import proportional_face_widths as ab4
from liber_primus.forensics.page_geometry.print_layout import line_centres
from liber_primus.statistics.line_breaking import breaks_before_ciphertext as ay
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

PART1 = 16
PART1_SEGMENTS = range(7)
INDENT = 100
LOW, HIGH = 0.9, 0.95
BEARING = 15
INNER = 4
GAP = 21
OVER = 100
TOP = 5
PITCH = (188.0, 196.1)


def main() -> None:
    """Match transcription lines to drawn lines, find the measure-setting line and print page pitches."""
    gw = ae2.widths()
    d = np.load(lp.GLYPHS)
    part = np.array([int(p) <= PART1 for p in d["page"]])
    runes = {1: 0, 2: 0}
    for s, page in t3.pages():
        runes[1 if s in PART1_SEGMENTS else 2] += sum(c in lp.IDX for c in page)
    print(f"python {sys.version.split()[0]}; store glyphs {len(part)}")
    cover = {1: part.sum() / runes[1], 2: (~part).sum() / runes[2]}
    indents: dict[int, list[bool]] = {1: [], 2: []}
    extents, pitch = [], {}
    for p in sorted(set(d["page"])):
        b = d["box"][d["page"] == p]
        ls = [idx for idx in ab4.lines(b) if len(idx)]
        starts = np.array([b[idx, 2].min() for idx in ls])
        indents[1 if int(p) <= PART1 else 2] += (starts > np.median(starts) + INDENT).tolist()
        extents += [b[idx, 3].max() - b[idx, 2].min() for idx in ls]
        c = sorted(line_centres(b))
        if int(p) <= PART1 and len(c) > 1:
            pitch[p] = float(np.median(np.diff(c)))
    for k in (1, 2):
        print(
            f"BA1 part {k}: transcription runes {runes[k]}; store coverage {cover[k]:.3f}; "
            f"indented image lines {np.mean(indents[k]):.3f} of {len(indents[k])}"
        )
    print(f"   part 1's transcription lines differ from its drawn lines {cover[1] < LOW and cover[2] >= HIGH}")
    widest = max(extents)
    rows = []
    for s in PART1_SEGMENTS:
        for k, page in enumerate(ay.lines(seg=s)):
            for n, x in enumerate(page):
                ws = [w for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
                ink = sum(gw[[lp.IDX[c] for c in w]].sum() for w in ws)
                count = sum(map(len, ws))
                model = ink + BEARING * count + 17 * (len(ws) - 1)
                drawn = ink + INNER * (count - len(ws)) + GAP * (len(ws) - 1)
                rows.append((model, drawn, s, k, n, count))
    print(f"BA2 widest image line anywhere {widest} px; five widest part-1 transcription lines (ink + {BEARING} px):")
    for model, drawn, s, k, n, count in sorted(rows, reverse=True)[:TOP]:
        print(
            f"   segment {s} page {k} line {n}: runes {count}; model {model:.0f} px; rendered estimate {drawn:.0f} px; "
            f"one drawn line {drawn <= widest + OVER}"
        )
    print(f"BA3 part-1 line pitch per image (part 2's 5-95% {PITCH[0]}-{PITCH[1]} px):")
    inside = [p for p, v in pitch.items() if PITCH[0] <= v <= PITCH[1]]
    print("   " + ", ".join(f"{p} {v:.1f}" for p, v in pitch.items()))
    print(f"   inside part 2's range: {', '.join(inside) or 'none'}")


if __name__ == "__main__":
    main()
