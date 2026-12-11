"""Roadmap #107: a line per stream from #106's logged maxima: #102's law fitted to the stream's copies across segments,
a Gumbel tail on its deviations at an overall 1% over every stream-segment pair, judged on the real maxima and on
#106's controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.stream_line_fit
"""

import re
from collections import defaultdict

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100

OUT = lp.RESULTS / "keysearch"
TABLE = OUT / "r106_stream_maxima_2026-11-01.tsv"
CONTROLS = OUT / "r106_texts_whole_scaled_2026-11-01.out"
CONTROL = re.compile(r"(-[\d.]+) control \d+: segment (\d+) whole, (.+?) (c = [pk] [+-] [pk]) offset")
SEGMENT_LINE = re.compile(r"segment (\d+): .*?line (-[\d.]+);")
ALPHA = 0.01


def differences(seg: int, *, solved: bool) -> int:
    """Return a segment's number of within-word differences."""
    words = lp.plain_segments()[seg] if solved else lp.segments()[seg][0]
    return len(r100.whole(words=words)[0]) - len(words)


def main() -> None:
    """Fit each stream's line and Gumbel tail to the logged copies and judge real maxima."""
    real, copies = defaultdict(dict), defaultdict(list)
    for row in TABLE.read_text().splitlines():
        name, seg, copy, sc, _ = row.split("\t")
        if int(copy) < 0:
            real[name][int(seg)] = float(sc)
        else:
            copies[name].append((int(seg), float(sc)))
    pairs = sum(len(v) for v in real.values())
    q = 1 - ALPHA / pairs
    old = {int(m[1]): float(m[2]) for m in SEGMENT_LINE.finditer(CONTROLS.read_text())}
    fits, hits, gain = {}, [], defaultdict(list)
    for name, pts in copies.items():
        segs = np.array([s for s, _ in pts])
        y = np.array([v for _, v in pts])
        x = 1 / np.sqrt([differences(seg=s, solved=False) for s in segs])
        b, a = np.polyfit(x, y, deg=1) if len(set(segs)) > 1 else (0.0, float(np.mean(y)))
        dev = y - (a + b * x)
        beta = float(np.std(dev)) * np.sqrt(6) / np.pi
        tail = float(np.mean(dev)) - 0.5772 * beta - beta * np.log(-np.log(q))
        fits[name] = (a, b, tail)
        for seg, sc in real[name].items():
            line = max(a + b / np.sqrt(differences(seg=seg, solved=False)) + tail, float(y[segs == seg].max()))
            gain[seg].append(old[seg] - line)
            if sc > line:
                hits.append((sc, line, name, seg))
    print(f"stream-segment pairs {pairs}; quantile 1 - {ALPHA}/{pairs}")
    for seg in sorted(gain):
        g = np.array(gain[seg])
        print(
            f"   segment {seg}: stream lines below #106's by {np.median(g):.3f} median, {g.min():.3f} to {g.max():.3f}"
        )
    ctrl = [(float(m[1]), int(m[2]), m[3]) for m in CONTROL.finditer(CONTROLS.read_text())]
    passed = 0
    for sc, seg, name in ctrl:
        a, b, tail = fits[name]
        line = a + b / np.sqrt(differences(seg=seg, solved=True)) + tail
        passed += sc > line
        print(f"   control {sc:.3f} segment {seg} {name}: stream line {line:.3f}; above {sc > line}")
    print(f"power gate: {passed} of {len(ctrl)} controls above their stream's line; test: {passed >= 18}")
    print(f"#107 lines per stream: real hits {len(hits)} of {pairs}")
    for sc, line, name, seg in sorted(hits, reverse=True)[:10]:
        print(f"   {sc:.3f} over {line:.3f}: {name} | segment {seg}")


if __name__ == "__main__":
    main()
