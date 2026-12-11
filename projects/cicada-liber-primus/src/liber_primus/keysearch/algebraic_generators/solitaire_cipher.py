"""Round #217: Schneier's Solitaire on 29 rune cards and two jokers, keyed by #008.3's words and lines, the primers,
#008.6's phrases and the koan sentences (Schneier's passphrase keying, plus the unkeyed deck); 440 stream values per
key through #008.2's stream search under the skip rule, with five planted controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.solitaire_cipher
"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

A, B, LENGTH, GATE = 30, 31, 440, 4
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def value(card: int) -> int:
    """Return the Solitaire value of a card, jokers counting as the top value."""
    return min(card, A)


def move(deck: list[int], card: int, n: int) -> None:
    """Move a joker down the deck by n places, wrapping past the end."""
    i = deck.index(card)
    deck.pop(i)
    j = i + n
    if j > len(deck):
        j -= len(deck)
    deck.insert(j, card)


def cut(deck: list[int], v: int) -> list[int]:
    """Return the deck after a count cut that leaves the bottom card in place."""
    return deck[v:-1] + deck[:v] + deck[-1:]


def step(deck: list[int]) -> list[int]:
    """Return the deck after one Solitaire step: both joker moves, the triple cut and the count cut."""
    move(deck=deck, card=A, n=1)
    move(deck=deck, card=B, n=2)
    a, b = sorted((deck.index(A), deck.index(B)))
    deck = deck[b + 1 :] + deck[a : b + 1] + deck[:a]
    return cut(deck=deck, v=value(deck[-1]))


def stream(phrase: list[int], n: int) -> np.ndarray:
    """Return n Solitaire key runes after keying the ordered 31-card deck with the phrase's runes."""
    deck = [*range(1, lp.N + 1), A, B]
    for r in phrase:
        deck = cut(deck=step(deck=deck), v=r + 1)
    out = []
    while len(out) < n:
        deck = step(deck=deck)
        card = deck[value(deck[0])]
        if card < A:
            out.append(card - 1)
    return np.array(out, dtype=np.int64)


def phrases() -> dict[str, list[int]]:
    """Return the passphrases that key the deck: the unkeyed deck, keywords, primers and koan sentences."""
    out = {"(unkeyed deck)": []} | k1.keyword_lists()
    out |= {w: runes(w) for w in k1.PRIMERS}
    for p in [*k1.PHRASES, *(s.upper() for s in k1._koan().split(". "))]:
        letters = re.sub(r"[^A-Z]", "", p.upper())
        if letters:
            out.setdefault(f"phrase {letters}", runes(letters))
    return out


def _work(item: tuple[str, list[int]]) -> list[tuple]:
    name, phrase = item
    k = stream(phrase=phrase, n=LENGTH)
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c=c, k=k, model=d2.MODEL)
        null, _ = e4.search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def main() -> None:
    """Run the planted controls and the Solitaire search over every passphrase."""
    rng = np.random.default_rng(217)
    ps = phrases()
    print(f"python {sys.version.split()[0]}; passphrases {len(ps)}; stream {LENGTH}", flush=True)
    names = sorted(n for n in ps if n.isalpha())
    picks = [k1.PRIMERS[0], "FIRFUMFERENFE"] + [names[j] for j in rng.choice(len(names), size=3, replace=False)]
    found, ctrl = 0, -99.0
    for name in picks:
        k = stream(phrase=ps[name], n=LENGTH)
        sc = e4.search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=5), k=k, model=HELD)[0]
        found += sc >= k1.HIT
        ctrl = max(ctrl, sc)
        print(f"   control {name}: {sc:.3f}", flush=True)
    print(f"controls reaching the line: {found} of {len(picks)}; gate {found >= GATE}", flush=True)
    # SOLITAIRE_PART i/n searches every nth passphrase by sorted name, from i, for parts under 30 minutes
    i, n = map(int, os.environ.get("SOLITAIRE_PART", "0/1").split("/"))
    part = {name: ps[name] for name in sorted(ps)[i::n]}
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, part.items(), chunksize=64) for r in rs]
    k1.report(
        label=f"#217 Solitaire on 31 cards, skip rule, part {i}/{n} ({len(part)} passphrases)", rows=rows, ctrl=ctrl
    )


if __name__ == "__main__":
    main()
