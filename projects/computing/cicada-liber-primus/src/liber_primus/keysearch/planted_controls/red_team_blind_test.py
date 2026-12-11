"""Roadmap #139: a red-team test. Planted segments are enciphered under five mechanisms no search models, plus the
modelled one as a baseline, each with #129's skip rule and per-word shift, and searched blind by #135's two-window
skip search against the stream the pipeline holds; a mechanism the search misses is a named gap.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.red_team_blind_test
"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import SINGLE
from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

MODEL, LINE, Q, EACH, COVERED, ROOM = "pooled", -4.908, 0.81, 8, 7, 8_000
MECHANISMS = ("baseline", "letters", "backwards", "pages", "layers", "double")


def letters(text: str) -> list[list[int]]:
    """Return rune words spelt letter by letter: no digraph runes, Q as CW, the rest as marker_rune.py spells them."""
    text = text.upper().replace("Q", "CW")
    return [[lp.LATIN.index(SINGLE.get(ch, ch)) for ch in w] for w in re.findall(r"[A-Z]+", text)]


def _pages(n: int) -> list[int]:
    for seg in range(len(lp.segments())):
        sizes = [len(t3.runes(x)) for s, x in t3.pages() if s == seg]
        if sum(sizes) == n:
            return np.cumsum(sizes)[:-1].tolist()
    raise ValueError(f"no segment of {n} runes")


def plan(seed: int) -> list[tuple]:
    """Return EACH controls per mechanism: (index, mechanism, segment, text, transform, offset, form, shift, layer)."""
    rng = np.random.default_rng(seed)
    held = {**r77.tiers()[0], **r77.tiers()[1]}
    # a key for a whole segment, read backwards or forwards from inside the text, needs about ten segments of room
    texts = sorted(t for t in set(held) & set(r77.raw()) if min(map(len, _streams(text=t, transform="rune"))) > ROOM)
    named = list(r95.streams())
    out = []
    for i in range(EACH * len(MECHANISMS)):
        mech = MECHANISMS[i % len(MECHANISMS)]
        seg = int(rng.choice(r100.CONTROL_SEGMENTS))
        text = texts[rng.integers(len(texts))]
        transform = ("rune", "prime", "phi(prime)", "running sum")[rng.integers(4)]
        form = tuple(r91.FORMS)[rng.integers(len(r91.FORMS))]
        shift = (named[rng.integers(len(named))], int(rng.integers(1_000)))
        layer = (named[rng.integers(len(named))], int(rng.integers(5_000)))
        out.append((i, mech, seg, text, transform, float(rng.random()), form, shift, layer))
    return out


@cache
def _streams(text: str, *, transform: str) -> tuple[np.ndarray, np.ndarray]:
    held = {**r77.tiers()[0], **r77.tiers()[1]}[text]
    return k1.transforms(ws=held)[transform], k1.transforms(ws=letters(r77.raw()[text]))[transform]


def _run(item: tuple) -> tuple[float, int]:
    i, mech, seg, text, transform, where, form, (sname, soff), (lname, loff) = item
    ws.use(model=MODEL)
    held, spelt = _streams(text=text, transform=transform)
    named = r95.streams()
    p, widx = r100.whole(words=ws.plaintexts(model=MODEL)[seg])
    room = 3 * len(p)
    k = spelt if mech == "letters" else held
    off = room + int(where * (len(k) - 2 * room))
    sign, kk = r91.FORMS[form]
    starts = set(_pages(len(p))) if mech == "pages" else set()
    rng = np.random.default_rng((139, i))
    c, j = [], 0

    def key(j: int) -> int:
        if mech == "backwards":
            return int(k[off - j])
        if mech == "layers":
            return int(k[off + j] + named[lname][loff + j])
        return int(k[off + j])

    for t, r in enumerate(p):
        if t in starts:
            j = 0
        if r == lp.F:
            c.append(lp.F)
            continue
        shift = int(named[sname][widx[t] + soff])
        x = int(sign * (r + kk * key(j) + shift) % lp.N)
        while c and x == c[-1] and rng.random() < Q:
            j += 2 if mech == "double" else 1
            x = int(sign * (r + kk * key(j) + shift) % lp.N)
        c.append(x)
        j += 1
    c = np.array(c)
    # REVERSED=1 searches the reversed text's stream instead, which the real searches also hold
    if os.environ.get("REVERSED") == "1":
        held = k1.transforms(ws=[w[::-1] for w in {**r77.tiers()[0], **r77.tiers()[1]}[text][::-1]])[transform]
    sc, _ = sk.search_skip(
        family="text", c=c, widx=widx, k=held.astype(np.int64), excl=seg, forms=tuple(r91.FORMS), scale=1, windows=2
    )
    return sc, int((c[1:] == c[:-1]).sum())


def main() -> None:
    """Search each planted mechanism blind and report which fall above the line."""
    items = plan(seed=139)
    if os.environ.get("REVERSED") == "1":
        items = [i for i in items if i[1] == "backwards"]
    print(f"python {sys.version.split()[0]}; controls {len(items)}; line {LINE}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(_run, items))
    for item, (sc, dbl) in zip(items, res, strict=True):
        i, mech, seg, text, transform, _, form, _, _ = item
        print(f"   {mech:9s} control {i}: segment {seg}, {text} :: {transform} {form} → {sc:.3f}; doublets {dbl}")
    for mech in MECHANISMS:
        found = sum(sc > LINE for item, (sc, _) in zip(items, res, strict=True) if item[1] == mech)
        print(f"{mech}: {found} of {EACH} above {LINE}; covered: {found >= COVERED}")


if __name__ == "__main__":
    main()
