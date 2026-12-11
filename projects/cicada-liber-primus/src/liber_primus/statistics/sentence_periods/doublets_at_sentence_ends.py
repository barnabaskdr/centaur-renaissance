"""Roadmap #052: the doublet rate across the unsolved pages' sentence ends, a key restart at sentence starts with
planted power, and the pairs a segment-boundary test would need.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.doublets_at_sentence_ends
"""

import itertools
import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.doublet_places import doublets_at_breaks as bd
from liber_primus.statistics.line_breaking import page_start_restart as as1
from liber_primus.statistics.line_start_excess import line_start_synthetic_pages as am

SHARES = (0.5, 1.0)
SETS = 100
POWER = 0.8
MIN_RUNES = 50


def texts() -> list[str]:
    """Return the iddqd master's segment texts, '$'-split as lp.segments splits them."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    return text[text.index("\n\n", text.index("Page")) :].split("$")[:-1]


def sentences(seg: str) -> tuple[list[tuple[int, int]], list[list[int]], list[list[int]]]:
    """Return the rune pairs spanning each period, and the words that follow a period and the other words."""
    pairs, last, dot = [], None, False
    for c in seg:
        if c == ".":
            dot = last is not None
        elif c in lp.IDX:
            if dot:
                pairs.append((last, lp.IDX[c]))
            last, dot = lp.IDX[c], False
    first, rest, after = [], [], False
    for tok in re.split(r"([-.&%§,;:\"]+)", seg.replace("/", "")):
        w = [lp.IDX[c] for c in tok if c in lp.IDX]
        if not w:
            after = after or "." in tok
            continue
        (first if after else rest).append(w)
        after = False
    return pairs, first, rest


def needed(p0: float, *, p1: float, tail: str) -> int:
    """Return the fewest pairs at which the alpha-level test of p0 reaches POWER when the true rate is p1."""
    for n in range(10, 100_000, 10):
        if (bd.lower if tail == "lower" else bd.upper)(k=0, n=n, p0=p0, p1=p1)[1] >= POWER:
            return n
    raise ValueError("no sample size below 100,000 reaches the power")


def restart(first: list[list[int]], rest: list[list[int]], gw: np.ndarray, rng) -> None:
    """Test a key restart at sentence starts and print the power of planted shares."""
    pool = [t for name, t in k1.texts().items() if name != "solved Liber Primus" and len(t) > len(first + rest)]
    size = len(first) + len(rest)
    print(f"BE2 sentence-initial words {len(first)}, other words {len(rest)}; power from {SETS} sets per share:")
    power = {}
    for q in SHARES:
        hits = []
        for _ in range(SETS):
            text = pool[int(rng.integers(len(pool)))]
            start = int(rng.integers(len(text) - size + 1))
            plain = text[start : start + size]
            flat = am.encipher(plain=[r for w in plain for r in w], family="stream", periods=(), rng=rng)
            cipher, at = [], 0
            for w in plain:
                cipher.append(flat[at : at + len(w)])
                at += len(w)
            k0 = int(rng.integers(lp.N))
            chosen = set(rng.choice(size, size=len(first), replace=False).tolist())
            want = [
                [(plain[j][0] + k0) % lp.N, *cipher[j][1:]] if rng.random() < q else cipher[j] for j in sorted(chosen)
            ]
            other = [cipher[j] for j in range(size) if j not in chosen]
            obs, line = as1.test(sub=want, rest=other, gw=gw, rng=rng)
            hits.append(obs > line)
        power[q] = float(np.mean(hits))
        print(f"   q {q}: detected in {power[q]:.2f}")
    obs, line = as1.test(sub=first, rest=rest, gw=gw, rng=rng)
    informative = power[max(SHARES)] >= POWER
    print(f"   real: IoC {obs:.3f} against 99th {line:.3f}; above {obs > line}; informative {informative}")
    print(f"   restart at every sentence start excluded {informative and obs <= line}; supported {obs > line}")


def main() -> None:
    """Run the sentence-end doublet rate, the restart test and the segment-boundary pair count."""
    rng = np.random.default_rng(3301)
    gw = ae2.widths()
    segs = lp.segments()
    streams = {i: [r for w in segs[i][0] for r in w] for i in lp.UNSOLVED}
    streams = {i: s for i, s in streams.items() if len(s) > MIN_RUNES}
    total = sum(len(s) - 1 for s in streams.values())
    rate = sum(sum(a == b for a, b in itertools.pairwise(s)) for s in streams.values()) / total
    print(f"python {sys.version.split()[0]}; book rate {rate:.4f} over {total} pairs; segments {len(streams)}")
    pairs, first, rest = [], [], []
    for i, seg in enumerate(texts()):
        if i in streams:
            p, f, r = sentences(seg=seg)
            pairs += p
            first += f
            rest += r
    n, k = len(pairs), sum(a == b for a, b in pairs)
    p_up, _ = bd.upper(k=k, n=n, p0=rate, p1=1 / lp.N)
    p_low, power = bd.lower(k=k, n=n, p0=1 / lp.N, p1=rate)
    print(f"BE1 sentence-end pairs {n}; power against 1/29 at the book rate {power:.3f}")
    print(f"   doublets {k}; expected {n * rate:.1f} at the book rate, {n / lp.N:.1f} at 1/29")
    print(f"   upper-tail p against the book rate {p_up:.4f}; lower-tail p against 1/29 {p_low:.4f}")
    verdict = "unchecked" if p_up < bd.ALPHA else "checked" if p_low < bd.ALPHA else "undecided"
    print(f"   pairs across sentence ends: {verdict}")
    restart(first=first, rest=rest, gw=gw, rng=rng)
    low, up = needed(p0=1 / lp.N, p1=rate, tail="lower"), needed(p0=rate, p1=1 / lp.N, tail="upper")
    print(f"BE3 pairs for power {POWER}: checked-like-others test {low}; unchecked test {up}")
    print(f"   expected doublets at those sizes: {low * rate:.1f} and {up / lp.N:.1f}")
    print(f"   boundary pairs available: unsolved to unsolved {len(streams) - 1}; whole book {len(segs) - 1}")


if __name__ == "__main__":
    main()
