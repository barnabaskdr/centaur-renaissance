"""Round #368: whether LP2's 86 doublets fall where a running sum of the cipher, reset per unit, is prime, which would
explain the skip rule's leak with no random element; running index or prime-value sums, before or through the pair.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums
"""

import itertools
import sys
from collections import Counter

import numpy as np
from scipy.stats import binom

from liber_primus.core import gematria as lp

LIMIT, FORMS = 200_000, 24
PV = lp.primes(lp.N)
_S = np.ones(LIMIT, dtype=bool)
_S[:2] = False
for _q in range(2, 448):
    if _S[_q]:
        _S[_q * _q :: _q] = False
TEXTS = lp.IDDQD.read_text(encoding="utf-8")
TEXTS = TEXTS[TEXTS.index("\n\n", TEXTS.index("Page")) :].split("$")[:-1]
ENDS = {"clause": ",;:.", "sentence": ".", "line": "/%", "page": "%", "word": "-,;:./%"}


def units(text: str) -> tuple[list[int], dict[str, list[int]]]:
    """Return a segment's runes and each rune's unit number, the transcription's marks being - word, / line, % page."""
    runes, seen, count = [], {k: [] for k in [*ENDS, "segment"]}, dict.fromkeys(ENDS, 0)
    for ch in text:
        if ch in lp.IDX:
            runes.append(lp.IDX[ch])
            seen["segment"].append(0)
            for k in ENDS:
                seen[k].append(count[k])
        else:
            for k, marks in ENDS.items():
                if ch in marks:
                    count[k] += 1
    return runes, seen


def sums(c: list[int], unit: list[int], value: list[int]) -> tuple[list[int], list[int]]:
    """Running sums at each adjacent pair: through the pair's first rune, and through its second."""
    before, through, s = [], [], 0
    for j, x in enumerate(c):
        if j and unit[j] != unit[j - 1]:
            s = 0
        s += value[x]
        if j:
            before.append(s - value[x])
            through.append(s)
    return before, through


def table(segs: list[tuple[list[int], dict[str, list[int]]]]) -> list[tuple]:
    """Return per-form doublet counts at prime running sums for every reset, value and pair side."""
    out = []
    for reset in [*ENDS, "segment"]:
        for vn, value in (("index", list(range(lp.N))), ("prime value", list(PV))):
            for which in (0, 1):
                hit = tot = base = n = 0
                for c, seen in segs:
                    s = sums(c, seen[reset], value)[which]
                    same = [c[j] == c[j + 1] and seen[reset][j] == seen[reset][j + 1] for j in range(len(c) - 1)]
                    prime = _S[np.array(s)]
                    hit += int(prime[same].sum())
                    tot += sum(same)
                    base += int(prime.sum())
                    n += len(s)
                p0 = base / n
                out.append((binom.sf(hit - 1, tot, p0), reset, vn, ("before", "through")[which], hit, tot, p0))
    return out


def plant(rng: np.random.Generator, seen: dict[str, list[int]], reset: str) -> list[int]:
    """A uniform stream that redraws every would-be doublet except where the running sum so far is prime."""
    out, s = [], 0
    for j, u in enumerate(seen[reset]):
        if j and u != seen[reset][j - 1]:
            s = 0
        x = int(rng.integers(lp.N))
        while j and x == out[-1] and not _S[s] and u == seen[reset][j - 1]:
            x = int(rng.integers(lp.N))
        s += int(PV[x])
        out.append(x)
    return out


def main() -> None:
    """Count doublets at prime sums on the unsolved segments, with a planted control."""
    segs = [units(TEXTS[i]) for i in lp.UNSOLVED]
    marks = Counter(ch for i in lp.UNSOLVED for ch in TEXTS[i] if ch not in lp.IDX)
    print(f"python {sys.version.split()[0]}; marks {marks.most_common(12)}", flush=True)
    print(
        f"runes {sum(len(c) for c, _ in segs)}; doublets {sum(a == b for c, _ in segs for a, b in itertools.pairwise(c))}",
        flush=True,
    )
    rng = np.random.default_rng(368)
    ps = [(c, s) for c, s in segs]
    planted = [(plant(rng, s, "clause"), s) for _, s in ps]
    best = next(r for r in table(planted) if r[1:4] == ("clause", "prime value", "before"))
    print(f"control: clause prime-value sums {best[4]} of {best[5]} doublets, base {best[6]:.3f}", flush=True)
    rows = sorted(table(segs), key=lambda r: r[0])
    for p, reset, vn, which, hit, tot, p0 in rows[:8]:
        print(
            f"   p {p:.4f} (Bonferroni {min(1, p * FORMS):.3f}) {reset}, {vn}, {which}: {hit} of {tot}, base {p0:.3f}",
            flush=True,
        )
    print(f"#368 forms {len(rows)}; highest share {max(r[4] / max(r[5], 1) for r in rows):.3f}", flush=True)


if __name__ == "__main__":
    main()
