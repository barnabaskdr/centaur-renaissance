"""Round #395: Oulipo N+k: each word of a prose text moved k entries through the Unix word list, then #393's word-shape
statistics, by k and by how long a word must be to move.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.word_list_displacement
"""

import os
import re
import sys
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods.unit_start_word_length import latin_units, rune_units
from liber_primus.statistics.word_shape_texts.technical_plaintext import stats

WEB2, REPS = Path("/usr/share/dict/web2"), 2000
KS, MINS = (0, 1, 2, 3, 5, 7, 10, 100, 1000), (1, 3, 4, 5)
LIST = sorted({w.lower() for w in WEB2.read_text(encoding="utf-8").split()})


def moved(text: str, k: int, least: int) -> str:
    """Return the text with each word moved k entries through the word list."""
    cache: dict[str, str] = {}

    def swap(m: re.Match) -> str:
        w = m.group().lower()
        if len(w) < least:
            return w
        if w not in cache:
            cache[w] = LIST[(bisect_left(LIST, w) + k) % len(LIST)]
        return cache[w]

    return re.sub(r"[A-Za-z]+", swap, text)


def _work(item: tuple) -> tuple:
    name, text, k, least = item
    return name, k, least, stats(latin_units(moved(text, k, least)))


def main() -> None:
    """Test the displaced texts against the unsolved word shape by k and word length."""
    rng = np.random.default_rng(395)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    boot = np.array([stats([real[j] for j in rng.integers(0, len(real), len(real))]) for _ in range(REPS)])
    lo, hi = np.quantile(boot, [0.005, 0.995], axis=0)
    print(
        f"python {sys.version.split()[0]}; list {len(LIST)}; low {np.round(lo, 3)}; high {np.round(hi, 3)}", flush=True
    )
    prose = {
        p.stem: p.read_text(encoding="utf-8", errors="ignore") for p in sorted((lp.RAW / "gutenberg").glob("pg*.txt"))
    }
    prose = {k: v for k, v in prose.items() if 500_000 < len(v) < 2_000_000}
    ks = (0,) if os.environ.get("CONTROLS_ONLY") else KS
    items = [(n, t, k, m) for n, t in prose.items() for k in ks for m in MINS if k or m == 1]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_work, items))
    cells: dict = {}
    for name, k, least, v in rows:
        cells.setdefault((k, least), []).append((name, v, bool(np.all(lo <= v) and np.all(np.array(v) <= hi))))
    for (k, least), vals in sorted(cells.items()):
        means = np.mean([v for _, v, _ in vals], axis=0)
        print(
            f"k {k}, words of {least}+: inside {sum(x for *_, x in vals)} of {len(vals)}; mean {np.round(means, 3)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
