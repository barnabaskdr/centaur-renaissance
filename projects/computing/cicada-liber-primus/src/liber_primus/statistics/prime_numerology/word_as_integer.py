"""Round #425: each word written as one integer in base 29: a product of its Gematria primes, or its Latin spelling
read in base 26, 27 or 32. The texts' range must meet the unsolved 99% intervals on #393's statistics and length
bins.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.word_as_integer
"""

import os
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.rsa_keystreams.signature_integers import digits
from liber_primus.statistics.sentence_periods.unit_start_word_length import rune_units
from liber_primus.statistics.word_insertion_nulls.fused_function_words import bins, fits, shape
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, WORDS, interval, tokens

PV = [int(p) for p in lp.primes(lp.N)]
PLANTS, BOOT = 40, 500


def spelt(word: str, base: int, low: int) -> int:
    """Return a Latin word read as an integer in the given base."""
    n = 0
    for ch in word:
        n = n * base + ord(ch) - ord("A") + low
    return n


def number(word: str, form: str) -> int:
    """Return a word as an integer under the given form."""
    if form == "prime product":
        return int(np.prod([PV[r] for r in runes(word)], dtype=object))
    base, low = {"base 26": (26, 0), "base 27": (27, 1), "base 32": (32, 1)}[form]
    return spelt(word, base, low)


FORMS = ("prime product", "base 26", "base 27", "base 32")


def lengths(words: list[str], form: str, cache: dict) -> np.ndarray:
    """Return the digit counts of the words under a form."""
    out = []
    for w in words:
        if (w, form) not in cache:
            cache[w, form] = max(1, len(digits(n=number(w, form))))
        out.append(cache[w, form])
    return np.array(out)


def bin_limits(units: list[list[int]], *, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return the 99 percent bootstrap limits of the length bins."""
    draw = [np.array([n for j in rng.integers(0, len(units), len(units)) for n in units[j]]) for _ in range(BOOT)]
    return tuple(np.quantile(np.array([bins(x) for x in draw]), [0.005, 0.995], axis=0))


def verdict(rows: np.ndarray, hist: np.ndarray, lim: tuple) -> tuple[bool, list[int]]:
    """Return whether the range meets the unsolved interval and the missed bins."""
    lo, hi, blo, bhi = lim
    miss = np.flatnonzero((hist.min(axis=0) > bhi) | (hist.max(axis=0) < blo)) + 1
    return fits(lo, hi, rows), miss.tolist()


def main() -> None:
    """Test each integer form against the unsolved statistics and length bins."""
    rng = np.random.default_rng(425)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    lim = (*interval(real, n=len(real), rng=rng), *bin_limits(real, rng=rng))
    print(f"python {sys.version.split()[0]}; low {np.round(lim[0], 3)}; high {np.round(lim[1], 3)}", flush=True)
    print(f"bin low {np.round(lim[2], 3)}\nbin high {np.round(lim[3], 3)}", flush=True)
    solved_u = [u for i in lp.SOLVED_PLAIN for u in rune_units(i=i)]
    words = {"solved": [lp.latin(w) for seg in lp.plain_segments() for w in seg]}
    first = {"solved": np.array([j == 0 for u in solved_u for j in range(len(u))])}
    for name in PROSE:
        ws, fl = tokens((lp.RAW / "gutenberg" / f"{name}.txt").read_text(encoding="utf-8", errors="ignore"))
        words[name], first[name] = ws, np.array(fl)
    cache: dict = {}
    table = {f: {n: lengths(ws, f, cache) for n, ws in words.items()} for f in FORMS}
    allowed: dict[str, int] = {}
    for form in FORMS:
        hits, misses = 0, []
        for _ in range(PLANTS):
            name = list(words)[int(rng.integers(1, len(words)))]
            ln, fl = table[form][name], first[name]
            at = int(rng.choice(np.flatnonzero(fl[: len(ln) - WORDS])))
            cut = np.flatnonzero(fl[at : at + WORDS])
            units = [u.tolist() for u in np.split(ln[at : at + WORDS], cut[1:])]
            plim = (*interval(units, n=len(units), rng=rng), *bin_limits(units, rng=rng))
            rest = [n for n in words if n != name]
            rows = np.array([shape(table[form][n], first[n]) for n in rest])
            hist = np.array([bins(table[form][n]) for n in rest])
            ok, miss = verdict(rows, hist, plim)
            hits += ok
            misses.append(len(miss))
        allowed[form] = int(np.quantile(misses, 0.95))
        print(f"plants {form}: {hits} of {PLANTS} fit; bins missed 95th percentile {allowed[form]}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    for form in FORMS:
        rows = np.array([shape(table[form][n], first[n]) for n in words])
        hist = np.array([bins(table[form][n]) for n in words])
        ok, miss = verdict(rows, hist, lim)
        print(
            f"{form}: three statistics fit {ok}; bins missed {miss}, allowed {allowed[form]}\n{np.round(rows, 3)}",
            flush=True,
        )
        print(f"bins {np.round(hist.mean(axis=0), 3)}", flush=True)


if __name__ == "__main__":
    main()
