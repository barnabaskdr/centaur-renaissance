"""Roadmap #005.2: how 3301's encryption tool behaved on the keyed solved segments (DIVINITY, FIRFUMFERENFE, the
page-56 totient stream). Which plaintext F runes were left in clear, where the key skipped, whether the key words
map C to F, and whether those segments already avoid ciphertext doublets.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.provenance.tool_quirks
"""

import itertools
import random

import numpy as np

from liber_primus.core import gematria as lp

KEYED = {i: lp.KNOWN[i] for i in (1, 5, 16)}
SHUFFLES = 2000


def key_runes(word: str) -> list[int]:
    """Return the Gematria indices of a Latin key word, reading two-letter runes greedily."""
    out, i = [], 0
    while i < len(word):
        if word[i : i + 2] in lp.LATIN and i + 1 < len(word):
            out.append(lp.LATIN.index(word[i : i + 2]))
            i += 2
        else:
            out.append(lp.LATIN.index({"C": "C", "K": "C", "V": "U", "Z": "S", "Q": "C"}.get(word[i], word[i])))
            i += 1
    return out


def model() -> lp.NGram:
    """Return the rune n-gram model trained on the solved plaintext segments."""
    segs = lp.segments()
    streams = []
    for i in lp.SOLVED_PLAIN:
        m = lp.KNOWN[i]
        flat = [r for w in segs[i][0] for r in w]
        streams.append(
            flat if m.name == "plain" else lp.decrypt(flat, sign=-1, shift=28 + m.shift, key=None, interrupt=set())
        )
    return lp.NGram(streams)


def doublets(s: list[int]) -> int:
    """Count adjacent equal runes in a sequence."""
    return sum(a == b for a, b in itertools.pairwise(s))


def word_of(words: list[list[int]], *, pos: int) -> tuple[int, int, int]:
    """Return the word index, offset and length of the word holding a rune position."""
    k = 0
    for wi, w in enumerate(words):
        if pos < k + len(w):
            return wi, pos - k, len(w)
        k += len(w)
    raise IndexError(pos)


def main() -> None:
    """Print the clear F runes, key skips, C-to-F mapping and doublet counts for each keyed segment."""
    m = model()
    segs = lp.segments()
    rng = random.Random(3301)
    for seg, how in KEYED.items():
        words = segs[seg][0]
        flat = [r for w in words for r in w]
        key = key_runes(how.key) if how.name == "vig" else lp.key_stream(len(flat), kind="totient")
        plain, inter = lp.beam_decrypt(flat, sign=1, shift=0, key=key, model=m, width=128)
        pf = [i for i, p in enumerate(plain) if p == lp.F]
        clear = sorted(inter)
        enc = [i for i in pf if i not in inter]
        print(
            f"== segment {seg} ({how.name} {how.key or 'phi(prime_i)'}), {len(flat)} runes, score {m.score(plain):.3f}"
        )
        print(f"   plaintext F: {len(pf)}; left in clear (key not advanced): {len(clear)}; enciphered: {len(enc)}")
        for label, pos in (("clear", clear), ("enciphered", enc)):
            for i in pos:
                wi, at, wl = word_of(words, pos=i)
                w = lp.latin([plain[j] for j in range(i - at, i - at + wl)])
                print(f"     {label:10s} rune {i:4d}  word {wi:3d} '{w}' letter {at + 1}/{wl}")
        if how.name == "vig":
            print(f"   key runes {key} = {lp.latin(key)}")
            if how.key == "FIRFUMFERENFE":
                for alt in ("CIRCUMFERENCE", "KIRKUMFERENKE"):
                    k2 = key_runes(alt)
                    p2, _ = lp.beam_decrypt(flat, sign=1, shift=0, key=k2, model=m, width=128)
                    print(f"   with key {alt} {k2}: score {m.score(p2):.3f}")
        d = doublets(flat)
        sh = []
        for _ in range(SHUFFLES):
            s = flat[:]
            rng.shuffle(s)
            sh.append(doublets(s))
        print(
            f"   ciphertext doublets {d}; shuffled mean {np.mean(sh):.1f}, 2.5–97.5% {np.percentile(sh, 2.5):.0f}–"
            f"{np.percentile(sh, 97.5):.0f}; plaintext doublets {doublets(plain)}"
        )
    plain_runes = [r for w in lp.plain_segments() for x in w for r in x]
    f_plain = plain_runes.count(lp.F) / len(plain_runes)
    unsolved = [r for i in lp.UNSOLVED for w in segs[i][0] for r in w]
    n, f_obs = len(unsolved), unsolved.count(lp.F) / len(unsolved)
    pred = f_plain + (1 - f_plain) / lp.N
    sd = (pred * (1 - pred) / n) ** 0.5
    print(f"== Does LP2 keep the F-in-clear rule? plaintext F rate {f_plain:.4f} on {len(plain_runes)} solved runes")
    print(
        f"   unsolved F share {f_obs:.4f} on {n} runes; F-in-clear predicts {pred:.4f} (sd {sd:.4f}, z {(f_obs - pred) / sd:.1f});"
        f" no rule predicts {1 / lp.N:.4f} (z {(f_obs - 1 / lp.N) / (1 / lp.N * (1 - 1 / lp.N) / n) ** 0.5:.1f})"
    )
    print("== Gematria Primus letters the solved keys use and their indices")
    for word in ("DIVINITY", "FIRFUMFERENFE", "CIRCUMFERENCE"):
        print(f"   {word}: {key_runes(word)}")


if __name__ == "__main__":
    main()
