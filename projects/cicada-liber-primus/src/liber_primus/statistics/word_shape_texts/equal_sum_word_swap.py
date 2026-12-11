"""Round #400: every word swapped for a common word of equal prime-value sum, on the solved text and held prose,
against the unsolved word shape: #393's mean length, 1-2 rune share and sentence-initial D. Only lengths matter
here.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.equal_sum_word_swap
"""

import os
import re
import sys
from collections import Counter

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD
from liber_primus.statistics.sentence_periods.unit_start_word_length import MARKS, rune_units
from liber_primus.statistics.word_shape_texts.technical_plaintext import stats

REPS, WINDOWS, WORDS, DRAWS, SOLVED_DRAWS = 2000, 500, 2928, 64, 500
LISTS = (5000, 20000)
ENGLISH = ("pg10", "pg1342", "pg1934", "pg2944", "pg31447", "pg38877", "pg45315", "pg5160", "pg574")
PROSE = ("pg10", "pg1342", "pg2944", "pg31447", "pg5160")
PV = np.array(lp.primes(lp.N))


def tokens(text: str) -> tuple[list[str], list[bool]]:
    """Words and whether each opens a unit, at #300's marks."""
    out: list[str] = []
    first: list[bool] = []
    for u in re.split(MARKS, text):
        ws = re.findall(r"[A-Z]+", u.upper())
        out += ws
        first += [i == 0 for i in range(len(ws))]
    return out, first


def shape(lengths: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Return the mean length, short share and sentence-initial difference."""
    return np.array(
        [lengths.mean(), (lengths <= 2).mean(), lengths[first].mean() - lengths[~first].mean()], dtype=float
    )


class Lists:
    """Word sums and lengths of a frequency list, with DRAWS drawn replacement lengths per word sum and self length."""

    def __init__(self, counts: Counter, *, size: int) -> None:
        ws = [w for w, _ in counts.most_common(size)]
        self.freq = np.array([counts[w] for w in ws], dtype=float)
        rs = [runes(w) for w in ws]
        self.sums = np.array([int(PV[r].sum()) for r in rs])
        self.lens = np.array([len(r) for r in rs])
        self.ws = ws
        self.pool = {int(s): np.flatnonzero(self.sums == s) for s in np.unique(self.sums)}

    def table(self, vocab: list[str], weighted: bool, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        """Replacement lengths per vocabulary word, never the word itself; a word with no partner stays."""
        at = {w: i for i, w in enumerate(self.ws)}
        out = np.zeros((len(vocab), DRAWS), dtype=np.int64)
        kept = 0
        for i, w in enumerate(vocab):
            r = runes(w)
            pool = self.pool.get(int(PV[r].sum()), np.array([], dtype=np.int64))
            pool = pool[pool != at.get(w, -1)]
            if not len(pool):
                out[i] = len(r)
                kept += 1
                continue
            p = self.freq[pool] / self.freq[pool].sum() if weighted else None
            out[i] = self.lens[rng.choice(pool, DRAWS, p=p)]
        return out, kept / len(vocab)


def inside(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Return whether each row lies inside the interval."""
    return np.all((lo <= v) & (v <= hi), axis=-1)


def interval(real: list[list[int]], *, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return the 99 percent bootstrap interval of the unsolved word shape."""
    boot = np.array([stats([real[j] for j in rng.integers(0, len(real), n)]) for _ in range(REPS)])
    return tuple(np.quantile(boot, [0.005, 0.995], axis=0))


def windows(ids, first, table, lo, hi, rng) -> tuple[float, np.ndarray]:
    """Return the in-interval share and shapes of windows of swapped words."""
    opens = np.flatnonzero(first)
    opens = opens[opens < len(ids) - WORDS]
    vs = []
    for at in rng.choice(opens, WINDOWS):
        part = ids[at : at + WORDS]
        lengths = table[part, rng.integers(0, DRAWS, WORDS)] if table.ndim == 2 else table[part]
        vs.append(shape(lengths, first[at : at + WORDS]))
    vs = np.array(vs)
    return float(inside(vs, lo, hi).mean()), vs.mean(axis=0)


def review(counts: Counter, *, toks: dict, rng: np.random.Generator) -> None:
    """Trigram score of swapped 200-rune heads: at or above -4.50, the skip searches would already have read a swap."""
    for size in LISTS:
        words = Lists(counts, size=size)
        rw = [runes(w) for w in words.ws]
        for name, (ws, _) in toks.items():
            plain, swapped = [], []
            for at in rng.integers(0, len(ws) - 100, 200):
                run = [runes(w) for w in ws[at : at + 100]]
                plain.append([r for w in run for r in w][:200])
                out = []
                for w in run:
                    pool = words.pool.get(int(PV[w].sum()), np.array([], dtype=np.int64))
                    pool = pool[[rw[j] != w for j in pool]] if len(pool) else pool
                    out += rw[int(rng.choice(pool, p=words.freq[pool] / words.freq[pool].sum()))] if len(pool) else w
                swapped.append(out[:200])
            a, b = [HELD.score_batch(np.array([s for s in x if len(s) == 200])) for x in (plain, swapped)]
            print(
                f"review top {size} {name}: plain {a.mean():.3f}; swapped {b.mean():.3f}, best {b.max():.3f}",
                flush=True,
            )


def main() -> None:
    """Swap words for equal-sum common words and test the unsolved word shape."""
    rng = np.random.default_rng(400)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    lo, hi = interval(real, n=len(real), rng=rng)
    print(f"python {sys.version.split()[0]}; low {np.round(lo, 3)}; high {np.round(hi, 3)}", flush=True)

    counts: Counter = Counter()
    toks = {}
    for name in ENGLISH:
        ws, first = tokens((lp.RAW / "gutenberg" / f"{name}.txt").read_text(encoding="utf-8", errors="ignore"))
        counts.update(ws)
        if name in PROSE:
            toks[name] = (ws, first)
    print(f"list words {len(counts)}; prose texts {len(toks)}", flush=True)

    solved_w = [w for seg in lp.plain_segments() for w in seg]
    solved_u = [u for i in lp.SOLVED_PLAIN for u in rune_units(i=i)]
    if not [len(w) for w in solved_w] == [n for u in solved_u for n in u]:
        raise ValueError("failed check: [len(w) for w in solved_w] == [n for u in solved_u for n in u]")
    solved_first = np.array([j == 0 for u in solved_u for j in range(len(u))])
    solved_len = np.array([len(w) for w in solved_w])
    slo, shi = interval(real, n=len(solved_u), rng=rng)
    plain = shape(solved_len, solved_first)
    print(
        f"solved units {len(solved_u)} words {len(solved_w)}; {np.round(plain, 3)}; low {np.round(slo, 3)}; high {np.round(shi, 3)}"
    )
    self_boot = np.array(
        [stats([solved_u[j] for j in rng.integers(0, len(solved_u), len(solved_u))]) for _ in range(REPS)]
    )
    print(f"control, solved resampled, share inside {inside(self_boot, slo, shi).mean():.3f}", flush=True)
    real_boot = np.array([stats([real[j] for j in rng.integers(0, len(real), len(real))]) for _ in range(REPS)])
    print(f"control, unsolved resampled, share inside {inside(real_boot, lo, hi).mean():.3f}", flush=True)

    big = Lists(counts, size=LISTS[1])
    prepared = {}
    for name, (ws, first) in toks.items():
        vocab = sorted(set(ws))
        at = {w: i for i, w in enumerate(vocab)}
        prepared[name] = (vocab, np.array([at[w] for w in ws]), np.array(first))
        lens = np.array([len(runes(w)) for w in vocab])
        share, mean = windows(prepared[name][1], prepared[name][2], lens, lo, hi, rng)
        anyw = big.lens[rng.integers(0, len(big.lens), (len(vocab), DRAWS))]
        ashare, amean = windows(prepared[name][1], prepared[name][2], anyw, lo, hi, rng)
        print(
            f"control {name}: unswapped {np.round(mean, 3)} {share:.3f}; any list word {np.round(amean, 3)} {ashare:.3f}",
            flush=True,
        )
    if os.environ.get("CONTROLS_ONLY"):
        return
    if os.environ.get("REVIEW_ONLY"):
        review(counts, toks=toks, rng=rng)
        return

    for size in LISTS:
        words = Lists(counts, size=size)
        for weighted in (False, True):
            form = f"top {size} {'by frequency' if weighted else 'uniform'}"
            print(form, flush=True)
            s_ids: dict[tuple, int] = {}
            s_vocab = []
            for w in solved_w:
                t = tuple(w)
                if t not in s_ids:
                    s_ids[t] = len(s_vocab)
                    s_vocab.append(t)
            s_table = solved_table(words, vocab=s_vocab, weighted=weighted, rng=rng)
            draws = np.array(
                [
                    shape(
                        s_table[[s_ids[tuple(w)] for w in solved_w], rng.integers(0, DRAWS, len(solved_w))],
                        solved_first,
                    )
                    for _ in range(SOLVED_DRAWS)
                ]
            )
            print(
                f"   solved {np.round(draws.mean(axis=0), 3)}; inside {inside(draws, slo, shi).mean():.3f}", flush=True
            )
            for name, (vocab, ids, first) in prepared.items():
                table, kept = words.table(vocab, weighted, rng)
                share, mean = windows(ids, first, table, lo, hi, rng)
                print(f"   {name}: {np.round(mean, 3)}; inside {share:.3f}; no partner {kept:.3f}", flush=True)


def solved_table(words: Lists, *, vocab: list[tuple], weighted: bool, rng: np.random.Generator) -> np.ndarray:
    """As Lists.table for rune-tuple words, which cannot be matched to the list by spelling."""
    out = np.zeros((len(vocab), DRAWS), dtype=np.int64)
    for i, t in enumerate(vocab):
        pool = words.pool.get(int(PV[list(t)].sum()), np.array([], dtype=np.int64))
        pool = pool[[runes(words.ws[j]) != list(t) for j in pool]] if len(pool) else pool
        if not len(pool):
            out[i] = len(t)
            continue
        p = words.freq[pool] / words.freq[pool].sum() if weighted else None
        out[i] = words.lens[rng.choice(pool, DRAWS, p=p)]
    return out


if __name__ == "__main__":
    main()
