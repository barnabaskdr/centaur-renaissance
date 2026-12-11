"""Shared book-code engine from round #078 on: #074.2's word and letter cells, each scored against vectorised shuffles
from its own seed (text, level, segment and index way), so runs are parallel and reproducible. First-pass survivors
escalate to fresh shuffles under the tiered rule, stopping at the first that ties or wins.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.shared_engines.book_code_engine
"""

import hashlib
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_codes_and_word_keys import word_sum_book_codes as r74
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

HIT = -4.50
FIRST = 1_000
BATCH = 4_000
WORKERS = 12


@dataclass(frozen=True, slots=True)
class Cell:
    text: str
    level: str
    segment: int
    way: str
    idx: np.ndarray
    real: float
    first_max: float


@dataclass(frozen=True, slots=True)
class Book:
    """Rune arrays of one text, laid out for vectorised word and letter shuffles."""

    flat: np.ndarray
    starts: np.ndarray
    lens: np.ndarray

    @classmethod
    def of(cls, ws: list[list[int]]) -> Book:
        """Build a book from a list of words as flat runes with word starts and lengths."""
        lens = np.array([len(w) for w in ws])
        return cls(flat=np.array([r for w in ws for r in w]), starts=np.cumsum(lens) - lens, lens=lens)

    def runes(self, level: str, seqs: np.ndarray) -> np.ndarray:
        """Return the rune rows of each index sequence, as (sequences, runes)."""
        if level == "letter":
            return self.flat[seqs]
        ln, st = self.lens[seqs], self.starts[seqs]
        off = np.cumsum(ln, axis=1) - ln
        pos = np.repeat((st - off).ravel(), ln.ravel()).reshape(len(seqs), -1) + np.arange(int(ln[0].sum()))
        return self.flat[pos]


def seed(*parts: object) -> int:
    """Return a 64-bit seed hashed from the parts."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def segment_sums() -> dict[int, np.ndarray]:
    """Return each long unsolved segment's word GP sums."""
    segs = lp.segments()
    return {i: np.array([t3.gsum(w) for w in segs[i][0]]) for i in lp.UNSOLVED if sum(map(len, segs[i][0])) >= 200}


def shuffled(idx: np.ndarray, n: int, rng) -> np.ndarray:
    """Return n independent random permutations of the index array, one per row."""
    return idx[np.argsort(rng.random((n, len(idx))), axis=1)]


def _text_cells(item: tuple[str, list[list[int]]]) -> list[Cell]:
    name, ws = item
    book = Book.of(ws)
    out = []
    for level in ("word", "letter"):
        n = len(ws) if level == "word" else len(book.flat)
        for i, s in segment_sums().items():
            for way, v in r74.ways(s=s, n=n).items():
                if len(v) < 3:
                    continue
                rng = np.random.default_rng(seed(name, level, i, way))
                sc = d2.MODEL.score_batch(book.runes(level=level, seqs=np.vstack([v, shuffled(v, FIRST, rng)])))
                out.append(Cell(name, level, i, way, v, float(sc[0]), float(sc[1:].max())))
    return out


def cells(texts: dict[str, list[list[int]]]) -> list[Cell]:
    """Return every text's first-pass cells, scored in parallel."""
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return [c for cs in pool.map(_text_cells, texts.items()) for c in cs]


def escalate(cell: Cell, *, ws: list[list[int]], need: int) -> tuple[bool, int]:
    """Return whether the cell beats `need` fresh shuffles, and how many were drawn before it stopped."""
    book = Book.of(ws)
    rng = np.random.default_rng(seed("escalate", cell.text, cell.level, cell.segment, cell.way))
    done = 0
    while done < need:
        b = min(BATCH, need - done)
        sc = d2.MODEL.score_batch(book.runes(level=cell.level, seqs=shuffled(cell.idx, b, rng)))
        if (sc >= cell.real).any():
            return False, done + int(np.argmax(sc >= cell.real)) + 1
        done += b
    return True, done


def tier(label: str, texts: dict[str, list[list[int]]], alpha: float) -> int:
    """Run one tier under the rule from #077 on, print its report and return its hits."""
    cs = cells(texts)
    need = math.ceil(len(cs) / alpha)
    surv = [c for c in cs if c.real > c.first_max]
    print(f"{label}: texts {len(texts)}; cells {len(cs)}; threshold {alpha / len(cs):.3g}; escalation shuffles {need}")
    print(f"   first-pass survivors {len(surv)} (expected {len(cs) / (FIRST + 1):.2f})")
    hits = 0
    for c in sorted(surv, key=lambda c: c.first_max - c.real):
        ok, drawn = escalate(cell=c, ws=texts[c.text], need=need)
        hit = ok and c.real >= HIT
        hits += hit
        print(
            f"   {'HIT ' if hit else ''}{c.real:.3f} (first-pass max {c.first_max:.3f}) {c.text} | {c.level}, "
            f"segment {c.segment}, {c.way}, items {len(c.idx)}; escalation {'beat all' if ok else 'lost'} at {drawn}"
        )
    print(f"   hits {hits}", flush=True)
    return hits


def controls() -> bool:
    """Run #074.2's word and letter Urizen controls through the engine and return whether both pass."""
    ws = r74.texts()[r74.CONTROL]
    book = Book.of(ws)
    plain = [w for w in lp.plain_segments()[3] if w]
    first: dict[tuple, int] = {}
    for j, w in enumerate(ws):
        first.setdefault(tuple(w), j)
    word = np.array([first[tuple(w)] for w in plain if tuple(w) in first])
    rng = np.random.default_rng(seed("control"))
    runes = [r for w in plain for r in w][: len(word)]
    letter = np.array([rng.choice(np.flatnonzero(book.flat == r)) for r in runes])
    ok = True
    for level, v in (("word", word), ("letter", letter)):
        sc = d2.MODEL.score_batch(book.runes(level=level, seqs=np.vstack([v, shuffled(v, FIRST, rng)])))
        passes = sc[0] >= HIT and sc[0] > sc[1:].max()
        ok &= bool(passes)
        print(f"   {level} control: {sc[0]:.3f}, shuffle max {sc[1:].max():.3f}; passes {passes}", flush=True)
    return ok


def main() -> None:
    """Run the engine's self-check controls."""
    print(f"python {sys.version.split()[0]}; book-code engine self-check")
    controls()


if __name__ == "__main__":
    main()
