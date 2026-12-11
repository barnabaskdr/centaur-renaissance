"""Round #408: a doublet-free text with about a tenth of positions overwritten in place by a rule. Each doublet must
touch the overwritten set, so all 86 fall in a few residues of the counter driving the rule, whatever is written.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.overwritten_positions
"""

import itertools
import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS

MS, NULLS, PLANTS, DENSITY = range(5, 31), 200, 10, 0.15
WORD_MARKS, LINE_MARKS, PAGE_MARKS = "-,;:./%", "/%", "%"
MASKS = {m: np.array(list(itertools.combinations(range(m), max(1, round(m / 10))))) for m in MS}


def counters() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Runes, segment ids and every counter a rule could read, from the transcription's marks."""
    rows, c, seg = [], [], []
    word = line = page = 0
    for i in lp.UNSOLVED:
        at = in_word = in_line = in_page = 0
        for ch in TEXTS[i]:
            if ch in lp.IDX:
                rows.append((len(c), at, word, in_word, line, in_line, page, in_page))
                c.append(lp.IDX[ch])
                seg.append(i)
                at, in_word, in_line, in_page = at + 1, in_word + 1, in_line + 1, in_page + 1
            else:
                word, in_word = (word + 1, 0) if ch in WORD_MARKS else (word, in_word)
                line, in_line = (line + 1, 0) if ch in LINE_MARKS else (line, in_line)
                page, in_page = (page + 1, 0) if ch in PAGE_MARKS else (page, in_page)
    names = ("text position", "segment position", "word number", "rune in word")
    names += ("line number", "rune in line", "page number", "rune in page")
    t = np.array(rows, dtype=np.int64)
    out = {n: t[:, j] for j, n in enumerate(names)}
    p = np.array(lp.primes(len(c)), dtype=np.int64)
    return np.array(c), np.array(seg), out | {"phi(p_n)": p - 1, "p_n": p}


def best(ctr: np.ndarray, at: np.ndarray) -> tuple[int, int, tuple]:
    """Best count of pairs with either rune in a residue set overwriting at most DENSITY of the text, over m and set."""
    top = (0, 0, ())
    for m in MS:
        a, b = ctr[at] % m, ctr[at + 1] % m
        sets = MASKS[m][(np.bincount(ctr % m, minlength=m) / len(ctr))[MASKS[m]].sum(axis=1) <= DENSITY]
        if not len(sets):
            continue
        hit = (sets[:, None, :] == a[None, :, None]) | (sets[:, None, :] == b[None, :, None])
        n = hit.any(axis=2).sum(axis=1)
        j = int(n.argmax())
        if n[j] > top[0]:
            top = (int(n[j]), m, tuple(sets[j].tolist()))
    return top


def plant(ctr: np.ndarray, seg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a doublet-free cipher whose overwritten positions follow a random-modulus counter."""
    m = int(rng.integers(7, 31))
    keep = rng.choice(m, max(1, round(m / 10)), replace=False)
    c = np.zeros(len(ctr), dtype=np.int64)
    c[0] = rng.integers(lp.N)
    for i in range(1, len(c)):
        c[i] = (c[i - 1] + rng.integers(1, lp.N)) % lp.N
    over = np.isin(ctr % m, keep)
    c[over] = rng.integers(0, lp.N, int(over.sum()))
    return np.flatnonzero((c[1:] == c[:-1]) & (seg[1:] == seg[:-1]))


def main() -> None:
    """Test doublet residues of each counter against plants and print the result."""
    rng = np.random.default_rng(408)
    c, seg, ctrs = counters()
    pairs = np.flatnonzero(seg[1:] == seg[:-1])
    real = np.flatnonzero((c[1:] == c[:-1]) & (seg[1:] == seg[:-1]))
    print(f"python {sys.version.split()[0]}; runes {len(c)}; doublets {len(real)}", flush=True)
    f = np.bincount(c, minlength=lp.N) / len(c)
    for lag in (1, 2, 3):
        same = seg[lag:] == seg[:-lag]
        n, e = int(((c[lag:] == c[:-lag]) & same).sum()), same.sum() * float(f @ f)
        print(f"lag {lag}: matches {n}, expected {e:.1f}, z {(n - e) / np.sqrt(e):.2f}", flush=True)
    for name in ("text position", "rune in line", "word number", "phi(p_n)"):
        runs = []
        for _ in range(PLANTS):
            at = plant(ctrs[name], seg, rng)
            runs.append((len(at), best(ctrs[name], at)[0]))
        print(f"controls {name}: (doublets, covered) {sorted(runs)}", flush=True)
    nulls = {
        n: [best(v, rng.choice(pairs, len(real), replace=False))[0] for _ in range(NULLS)] for n, v in ctrs.items()
    }
    worst = max(max(v) for v in nulls.values())
    print(f"null max over forms {worst}; per form {[max(v) for v in nulls.values()]}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    for name, v in ctrs.items():
        n, m, s = best(v, real)
        print(f"{name}: covered {n} of {len(real)}, m {m}, set {s}; null max {max(nulls[name])}", flush=True)


if __name__ == "__main__":
    main()
