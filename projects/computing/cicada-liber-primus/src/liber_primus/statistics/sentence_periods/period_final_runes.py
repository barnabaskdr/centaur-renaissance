"""Roadmap #053: a key cycle ending at sentence ends in the runes before each period, surviving doublets' positions
modulo a period, and the doublet rate over pairs spanning a period or a page end.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.period_final_runes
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
from liber_primus.statistics.sentence_periods import doublets_at_sentence_ends as be

SHARES = (0.5, 1.0)
SETS = 100
POWER = 0.8
PERIODS = range(2, 61)
NULLS = 20_000
PLANTED = (5, 10, 30)
ALPHA = 0.01 / len(PERIODS)


def finals(seg: str) -> tuple[list[list[int]], list[list[int]]]:
    """Return the words that precede a period and the other words, as in be1_sentences.sentences."""
    toks = re.split(r"([-.&%§,;:\"]+)", seg.replace("/", ""))
    last, rest, prev = [], [], None
    for tok in toks:
        w = [lp.IDX[c] for c in tok if c in lp.IDX]
        if w:
            if prev is not None:
                rest.append(prev)
            prev = w
        elif "." in tok and prev is not None:
            last.append(prev)
            prev = None
    if prev is not None:
        rest.append(prev)
    return last, rest


def cycle_end(last: list[list[int]], *, rest: list[list[int]], gw: np.ndarray, rng) -> None:
    """Test a key cycle ending at sentence ends and print the power of planted shares."""
    want_r, rest_r = [w[::-1] for w in last], [w[::-1] for w in rest]
    pool = [t for name, t in k1.texts().items() if name != "solved Liber Primus" and len(t) > len(last + rest)]
    size = len(last) + len(rest)
    print(f"BF1 sentence-final words {len(last)}, other words {len(rest)}; power from {SETS} sets per share:")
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
                cipher.append(flat[at : at + len(w)][::-1])
                at += len(w)
            k0 = int(rng.integers(lp.N))
            chosen = set(rng.choice(size, size=len(last), replace=False).tolist())
            want = [
                [(plain[j][-1] + k0) % lp.N, *cipher[j][1:]] if rng.random() < q else cipher[j] for j in sorted(chosen)
            ]
            other = [cipher[j] for j in range(size) if j not in chosen]
            obs, line = as1.test(sub=want, rest=other, gw=gw, rng=rng)
            hits.append(obs > line)
        power[q] = float(np.mean(hits))
        print(f"   q {q}: detected in {power[q]:.2f}")
    obs, line = as1.test(sub=want_r, rest=rest_r, gw=gw, rng=rng)
    informative = power[max(SHARES)] >= POWER
    print(f"   real: IoC {obs:.3f} against 99th {line:.3f}; above {obs > line}; informative {informative}")
    print(f"   cycle ending at every period excluded {informative and obs <= line}; supported {obs > line}")


def chi(pos: np.ndarray, k: int, expect: np.ndarray) -> np.ndarray:
    """Return the residue chi-square of each row of positions against the expected residue counts."""
    rows = np.arange(pos.shape[0])[:, None] * k
    counts = np.bincount((rows + pos % k).ravel(), minlength=pos.shape[0] * k).reshape(pos.shape[0], k)
    return ((counts - expect) ** 2 / expect).sum(axis=1)


def residues(streams: list[list[int]], *, rng) -> None:
    """Test the surviving doublet positions modulo each period against a null."""
    pairs = np.concatenate([np.arange(len(s) - 1) for s in streams])
    real = np.array([j for s in streams for j in range(len(s) - 1) if s[j] == s[j + 1]])
    n = len(real)
    null = np.array([rng.choice(pairs, size=n, replace=False) for _ in range(NULLS)])
    expect = {k: np.bincount(pairs % k, minlength=k) / len(pairs) * n for k in PERIODS}
    dist = {k: np.sort(chi(pos=null, k=k, expect=expect[k])) for k in PERIODS}

    def pvals(pos: np.ndarray) -> dict[int, float]:
        stat = {k: chi(pos=pos[None, :], k=k, expect=expect[k])[0] for k in PERIODS}
        return {k: (1 + NULLS - np.searchsorted(dist[k], stat[k], side="left")) / (NULLS + 1) for k in PERIODS}

    print(f"BF2 survivors {n} over {len(pairs)} pairs; null sets {NULLS}; threshold {ALPHA:.5f}")
    for k in PLANTED:
        hits = 0
        for _ in range(SETS):
            half = rng.choice(k, size=k // 2, replace=False)
            pos = rng.choice(pairs[np.isin(pairs % k, half)], size=n, replace=False)
            hits += min(pvals(pos=pos).values()) < ALPHA
        print(f"   power, survivors on half the residues at k {k}: {hits / SETS:.2f}")
    p = pvals(pos=real)
    best = min(p, key=lambda k: p[k])
    print(f"   real: smallest p {p[best]:.5f} at k {best}; ks below 0.05 {[k for k in PERIODS if p[k] < 0.05]}")
    print(f"   cycle supported {p[best] < ALPHA}")


def pooled(texts: list[str], keep: set[int], rate: float) -> None:
    """Print the doublet rate over pairs spanning a period or a page end."""
    pairs = []
    for i, seg in enumerate(texts):
        if i not in keep:
            continue
        last, marks = None, set()
        for c in seg:
            if c in lp.IDX:
                if last is not None and marks & {".", "%"}:
                    pairs.append((last, lp.IDX[c]))
                last, marks = lp.IDX[c], set()
            else:
                marks.add(c)
    n, k = len(pairs), sum(a == b for a, b in pairs)
    p_up, _ = bd.upper(k=k, n=n, p0=rate, p1=1 / lp.N)
    p_low, power = bd.lower(k=k, n=n, p0=1 / lp.N, p1=rate)
    print(f"BF3 pairs spanning a period or page end {n}; power against 1/29 {power:.3f}")
    print(f"   doublets {k}; expected {n * rate:.1f} at the book rate, {n / lp.N:.1f} at 1/29")
    print(f"   upper-tail p against the book rate {p_up:.4f}; lower-tail p against 1/29 {p_low:.4f}")


def main() -> None:
    """Run the final-rune cycle test, the residue test and the pooled pair rate."""
    rng = np.random.default_rng(3301)
    gw = ae2.widths()
    segs = lp.segments()
    streams = {i: [r for w in segs[i][0] for r in w] for i in lp.UNSOLVED}
    streams = {i: s for i, s in streams.items() if len(s) > be.MIN_RUNES}
    total = sum(len(s) - 1 for s in streams.values())
    rate = sum(sum(a == b for a, b in itertools.pairwise(s)) for s in streams.values()) / total
    print(f"python {sys.version.split()[0]}; book rate {rate:.4f}; segments {len(streams)}")
    texts = be.texts()
    last, rest = [], []
    for i in streams:
        a, b = finals(seg=texts[i])
        last += a
        rest += b
    cycle_end(last=last, rest=rest, gw=gw, rng=rng)
    residues(streams=list(streams.values()), rng=rng)
    pooled(texts=texts, keep=set(streams), rate=rate)


if __name__ == "__main__":
    main()
