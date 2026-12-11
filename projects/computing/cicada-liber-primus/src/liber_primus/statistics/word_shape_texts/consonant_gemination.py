"""Round #501: Ormulum-style spelling, a consonant rune doubled after a short vowel, on the solved text and held prose,
against #393's three statistics. A random insertion at q 0.095 is the reference a shape test must pass first (#481).
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.consonant_gemination
"""

import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P
from liber_primus.statistics.sentence_periods.unit_start_word_length import rune_units
from liber_primus.statistics.word_insertion_nulls.fused_function_words import shape
from liber_primus.statistics.word_shape_texts.early_modern_spelling import HEAD, HEADS, spelt, units
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, WORDS, interval

SHORT = {lp.LATIN.index(v) for v in ("U", "O", "I", "E", "A", "AE", "Y")}
LONG = {lp.LATIN.index(v) for v in ("EO", "OE", "IA", "EA")}
UNDOUBLED = {lp.LATIN.index(v) for v in ("W", "H", "J")}
PLACES, RATES, Q = ("closed", "final", "medial", "open"), (1.0, 0.5, 0.25), 0.095
STRETCHES, PLANTS, STAND = 200, 8, 0.05
FULL = (("closed", 1.0), ("final", 1.0))
KEYS = {"phi(p_n)": (P - 1) % lp.N, "p_n": P % lp.N}


def doubled(r: int, *, nxt: int | None, place: str) -> bool:
    """Whether a rune after a short vowel doubles: closed is final or before a consonant, open is before a vowel."""
    vowel = nxt in SHORT or nxt in LONG
    if r in SHORT or r in LONG or r in UNDOUBLED:
        return False
    return {"closed": not vowel, "final": nxt is None, "medial": nxt is not None and not vowel, "open": vowel}[place]


def geminate(rs: list[list[int]], *, place: str, rate: float, rng: np.random.Generator) -> list[list[int]]:
    """Return the words with a consonant rune doubled at the given places and rate."""
    out = []
    for w in rs:
        o = []
        for j, r in enumerate(w):
            o.append(r)
            nxt = w[j + 1] if j + 1 < len(w) else None
            if j and w[j - 1] in SHORT and doubled(r, nxt=nxt, place=place) and (rate == 1.0 or rng.random() < rate):
                o.append(r)
        out.append(o)
    return out


def inserted(rs: list[list[int]], *, rng: np.random.Generator) -> list[list[int]]:
    """The reference: each rune doubled at q, whatever the rune, the length law with no spelling rule behind it."""
    return [[x for r in w for x in ([r, r] if rng.random() < Q else [r])] for w in rs]


def share(rs: list[list[int]], first: np.ndarray, lo, hi, rng: np.random.Generator) -> float:
    """Return the share of stretches whose shape falls inside the unsolved interval."""
    ln = np.array([len(w) for w in rs])
    opens = np.flatnonzero(first)
    opens = opens[opens < len(ln) - WORDS]
    rows = np.array([shape(ln[a : a + WORDS], first[a : a + WORDS]) for a in rng.choice(opens, STRETCHES)])
    return float(np.all((lo <= rows) & (rows <= hi), axis=1).mean())


def reach(rs: list[list[int]], rng: np.random.Generator) -> float:
    """Return the share of text heads that reach the trigram line of -4.5."""
    stream = np.array([r for w in rs for r in w])
    at = rng.integers(0, len(stream) - HEAD, HEADS)
    return float((HELD.score_batch(np.stack([stream[a : a + HEAD] for a in at])) >= -4.5).mean())


def plant(texts: dict, place: str, rate: float, rng: np.random.Generator) -> tuple[float, float]:
    """A stretch of a text under a form stands in for the unsolved text; returns own form found, bare prose passes."""
    names, own, bare = list(texts), 0, 0
    for _ in range(PLANTS):
        name = names[int(rng.integers(0, len(names)))]
        rs, first = texts[name]
        gem = geminate(rs, place=place, rate=rate, rng=rng)
        opens = np.flatnonzero(first)
        at = int(rng.choice(opens[opens < len(gem) - WORDS]))
        ln = np.array([len(w) for w in gem[at : at + WORDS]])
        lo, hi = interval(units(ln, first[at : at + WORDS]), n=500, rng=rng)
        rest = {n: t for n, t in texts.items() if n != name}
        own += any(
            share(geminate(r, place=place, rate=rate, rng=rng), f, lo, hi, rng) >= STAND for r, f in rest.values()
        )
        bare += any(share(r, f, lo, hi, rng) >= STAND for r, f in rest.values())
    return own / PLANTS, bare / PLANTS


def main() -> None:
    """Test geminated solved and held prose against the unsolved word shape."""
    rng = np.random.default_rng(501)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    lo, hi = interval(real, n=len(real), rng=rng)
    print(f"low {np.round(lo, 3)}; high {np.round(hi, 3)}", flush=True)
    solved = [w for seg in lp.plain_segments() for w in seg]
    s_first = np.array([j == 0 for i in lp.SOLVED_PLAIN for u in rune_units(i=i) for j in range(len(u))])
    texts = {}
    for name in PROSE:
        _, first, rs = spelt((lp.RAW / "gutenberg" / f"{name}.txt").read_text("utf-8", "ignore"))
        texts[name] = (rs, first)

    def line(tag: str, make) -> None:
        got = make(solved)
        sv = shape(np.array([len(w) for w in got]), s_first)
        added = sum(map(len, got)) / sum(map(len, solved)) - 1
        ins = bool(np.all((lo <= sv) & (sv <= hi)))
        shares = [share(make(r), f, lo, hi, rng) for r, f in texts.values()]
        print(
            f"{tag}: added {added:.3f}; solved {np.round(sv, 3)} inside {ins}; "
            f"stretch shares {np.round(shares, 3)}; reach {reach(make(texts['pg10'][0]), rng):.3f}",
            flush=True,
        )

    print(f"words solved {len(solved)}", flush=True)
    line("bare", lambda r: r)
    line("reference, inserted at q", lambda r: inserted(r, rng=rng))
    if os.environ.get("CONTROLS_ONLY"):
        for place in PLACES:
            for rate in RATES:
                print(f"plant {place} {rate}: own, bare {plant(texts, place, rate, rng)}", flush=True)
        return
    for place in PLACES:
        for rate in RATES:
            line(f"{place} {rate}", lambda r: geminate(r, place=place, rate=rate, rng=rng))  # noqa: B023 called at once
    held = lp.plain_segments()[3]
    for place, rate in FULL:
        rows = {n: reach(geminate(t[0], place=place, rate=rate, rng=rng), rng) for n, t in texts.items()}
        rs = [r for w in geminate(held, place=place, rate=rate, rng=rng) for r in w]
        for name, k in KEYS.items():
            got = []
            for _ in range(10):
                s, off = int(rng.integers(0, len(rs) - d2.HEAD)), int(rng.integers(0, 4000))
                c = k1.encipher(plain=rs[s : s + d2.HEAD], k=k[off:], off=0)
                got.append(search(c=c, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
            print(f"#501 {place} {rate}, {name}: {sum(g >= -4.5 for g in got)} of 10, worst {min(got):.3f}", flush=True)
        print(f"#501 {place} {rate}: reach by text {rows}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
