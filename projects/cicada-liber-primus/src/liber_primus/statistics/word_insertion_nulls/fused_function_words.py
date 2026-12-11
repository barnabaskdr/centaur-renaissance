"""Round #423: function words written as one rune fused to the next word, any subset of the ten commonest words at rate
1 or 0.5. A form fits if the range its fused texts span meets the unsolved 99% interval on #393's three statistics.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.fused_function_words
"""

import os
import sys
from collections import Counter

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD
from liber_primus.statistics.sentence_periods.unit_start_word_length import rune_units
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import ENGLISH, PROSE, WORDS, interval, tokens

RATES, TOP, POOL, NULLS, PLANTS, ANY = (1.0, 0.5), 10, 200, 1000, 40, 12
BINS = 12


def glue(ln: np.ndarray, *, first: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fuse each masked word, as one rune, to the next word of its unit; returns output lengths and opener flags."""
    join = np.r_[mask[:-1] & ~first[1:], False]
    starts = np.r_[True, ~join[:-1]]
    return np.bincount(np.cumsum(starts) - 1, np.where(join, 1, ln)).astype(np.int64), first[starts]


def shape(ln: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Return the mean, short share and first-word excess of word lengths."""
    return np.array([ln.mean(), (ln <= 2).mean(), ln[first].mean() - ln[~first].mean()])


def points(texts: dict, *, picks: tuple, rate: float, rng: np.random.Generator) -> np.ndarray:
    """One row of the three statistics per text, the whole text fused."""
    table = np.zeros(POOL + 1, dtype=bool)
    table[list(picks)] = True
    return np.array(
        [
            shape(*glue(ln, first=first, mask=table[ids] & (rng.random(len(ids)) < rate)))
            for ln, ids, first in texts.values()
        ]
    )


def fits(lo: np.ndarray, hi: np.ndarray, rows: np.ndarray) -> bool:
    """Return whether the range of fused rows meets the unsolved interval."""
    return bool(np.all((rows.min(axis=0) <= hi) & (lo <= rows.max(axis=0))))


def plant_rate(texts: dict, *, forms: list, swap: bool, rng: np.random.Generator, wide: list | None = None) -> float:
    """A plant is WORDS fused words of one text; the others must span it under its own form, or any of wide."""
    names, hits = list(texts), 0
    for _ in range(ANY if wide else PLANTS):
        name = names[int(rng.integers(1, len(names)))]
        picks, rate = forms[int(rng.integers(0, len(forms)))]
        ln, ids, first = texts[name]
        table = np.zeros(POOL + 1, dtype=bool)
        table[list(picks)] = True
        gl, gf = glue(ln, first=first, mask=table[ids] & (rng.random(len(ids)) < rate))
        at = int(rng.choice(np.flatnonzero(gf[: len(gl) - WORDS])))
        cut = np.flatnonzero(gf[at : at + WORDS])
        units = [u.tolist() for u in np.split(gl[at : at + WORDS], cut[1:])]
        lo, hi = interval(units, n=len(units), rng=rng)
        rest = {n: t for n, t in texts.items() if n != name}
        tries = wide or [(() if swap else picks, rate)]
        hits += any(fits(lo, hi, points(rest, picks=p, rate=r, rng=rng)) for p, r in tries)
    return hits / (ANY if wide else PLANTS)


def bins(lengths: np.ndarray) -> np.ndarray:
    """Return the capped word-length shares."""
    return np.bincount(np.minimum(lengths, BINS), minlength=BINS + 1)[1:] / len(lengths)


def spread(texts: dict, picks: tuple, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Length shares per text, one row of BINS shares each, the last pooling BINS runes and up."""
    table = np.zeros(POOL + 1, dtype=bool)
    table[list(picks)] = True
    rows = []
    for ln, ids, first in texts.values():
        rows.append(bins(glue(ln, first=first, mask=table[ids] & (rng.random(len(ids)) < rate))[0]))
    return np.array(rows)


def review(texts: dict, *, units: list, lo: np.ndarray, hi: np.ndarray, pool: list, rng: np.random.Generator) -> None:
    """Added after the rule's run: token mass without word choice, and the full length histogram."""
    every = tuple(range(POOL + 1))
    for share in (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        got = sum(fits(lo, hi, points(texts, picks=every, rate=share, rng=rng)) for _ in range(20))
        print(f"any token at {share}: {got} of 20 fit", flush=True)
    boot = np.array(
        [bins(np.array([n for j in rng.integers(0, len(units), len(units)) for n in units[j]])) for _ in range(500)]
    )
    blo, bhi = np.quantile(boot, [0.005, 0.995], axis=0)
    print(
        f"unsolved bins {np.round(boot.mean(axis=0), 3)}\nlow {np.round(blo, 3)}\nhigh {np.round(bhi, 3)}", flush=True
    )
    subsets = [tuple(n for n in range(TOP) if b >> n & 1) for b in range(1, 1 << TOP)]
    tally = []
    for picks, rate in [
        ((), 1.0),
        (every, 0.15),
        (every, 0.25),
        (every, 0.3),
        *[(p, r) for p in subsets for r in RATES],
    ]:
        rows = spread(texts, picks, rate, rng)
        miss = np.flatnonzero((rows.min(axis=0) > bhi) | (rows.max(axis=0) < blo)) + 1
        solved = int(((rows[0] > bhi) | (rows[0] < blo)).sum())
        tally.append((len(miss), solved, picks, rate, miss.tolist()))
    for t in tally[:4]:
        print(
            f"form {'none' if not t[2] else f'any token {t[3]}'}: bins missed {t[4]}; solved misses {t[1]}", flush=True
        )
    print(f"forms missing no bin {sum(t[0] == 0 for t in tally[4:])} of {len(tally) - 4}", flush=True)
    print(f"also clean on the solved text alone {sum(t[0] + t[1] == 0 for t in tally[4:])}", flush=True)
    for _m, sol, picks, rate, where in sorted(tally[4:], key=lambda t: t[:2])[:6]:
        print(f"{[pool[n] for n in picks]} {rate}: missed {where}; solved alone misses {sol}", flush=True)


def main() -> None:
    """Fuse subsets of the ten commonest words and test which fit the unsolved text."""
    rng = np.random.default_rng(423)
    units = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    lo, hi = interval(units, n=len(units), rng=rng)
    print(f"python {sys.version.split()[0]}; low {np.round(lo, 3)}; high {np.round(hi, 3)}", flush=True)

    counts: Counter = Counter()
    raw = {}
    for name in ENGLISH:
        ws, first = tokens((lp.RAW / "gutenberg" / f"{name}.txt").read_text(encoding="utf-8", errors="ignore"))
        counts.update(ws)
        if name in PROSE:
            raw[name] = (ws, np.array(first))
    pool = [w for w, _ in counts.most_common(POOL)]
    rank = {tuple(runes(w)): n for n, w in enumerate(pool)}
    print(f"words {pool[:TOP]}", flush=True)

    solved_w = [w for seg in lp.plain_segments() for w in seg]
    solved_u = [u for i in lp.SOLVED_PLAIN for u in rune_units(i=i)]
    texts = {
        "solved": (
            np.array([len(w) for w in solved_w]),
            np.array([rank.get(tuple(w), POOL) for w in solved_w]),
            np.array([j == 0 for u in solved_u for j in range(len(u))]),
        )
    }
    for name, (ws, first) in raw.items():
        spelt = [runes(w) for w in ws]
        ids = np.array([rank.get(tuple(r), POOL) for r in spelt])
        texts[name] = (np.array([len(r) for r in spelt]), ids, first)

    subsets = [tuple(n for n in range(TOP) if b >> n & 1) for b in range(1, 1 << TOP)]
    forms = [(p, r) for p in subsets for r in RATES]
    bare = points(texts, picks=(), rate=1.0, rng=rng)
    print(f"unfused texts\n{np.round(bare, 3)}\nunfused fit {fits(lo, hi, bare)}", flush=True)
    print(f"plants under their own form {plant_rate(texts, forms=forms, swap=False, rng=rng):.3f}", flush=True)
    print(f"plants against unfused texts {plant_rate(texts, forms=forms, swap=True, rng=rng):.3f}", flush=True)
    print(
        f"plants under any of 200 forms {plant_rate(texts, forms=forms, swap=False, rng=rng, wide=forms[::10]):.3f}",
        flush=True,
    )
    reach = {}
    for name, (ws, _) in raw.items():
        heads = []
        for at in rng.integers(0, len(ws) - 120, 200):
            out: list[int] = []
            for w in ws[at : at + 120]:
                out += runes(w)[:1] if w in pool[:5] else runes(w)
            heads.append(out[:200])
        reach[name] = round(float(HELD.score_batch(np.array(heads)).mean()), 3)
    print(f"reach of fused heads under the trigram model, top five words: {reach}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    if os.environ.get("REVIEW_ONLY"):
        review(texts, units=units, lo=lo, hi=hi, pool=pool, rng=rng)
        return

    rows = {f: points(texts, picks=f[0], rate=f[1], rng=rng) for f in forms}
    good = [f for f, r in rows.items() if fits(lo, hi, r)]
    print(f"forms {len(forms)}; fitting {len(good)}", flush=True)
    for picks, rate in sorted(good, key=lambda f: len(f[0]))[:8]:
        print(f"{[pool[n] for n in picks]} rate {rate}: {np.round(rows[picks, rate].mean(axis=0), 3)}", flush=True)
    null = 0
    for i in range(NULLS):
        size = len(subsets[int(rng.integers(0, len(subsets)))])
        picks = tuple(sorted(int(x) + TOP for x in rng.choice(POOL - TOP, size, replace=False)))
        null += fits(lo, hi, points(texts, picks=picks, rate=RATES[i % 2], rng=rng))
    print(f"null family, ten words from ranks {TOP + 1}-{POOL}: {null} of {NULLS} fit", flush=True)


if __name__ == "__main__":
    main()
