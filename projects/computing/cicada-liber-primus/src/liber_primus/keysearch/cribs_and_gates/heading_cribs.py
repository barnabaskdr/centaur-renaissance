"""Round #225: the solved sections' heading formulas, plus WELCOME and AN END, as cribs at each segment start whose
first word lengths match, their key fragments looked up in #008.1's streams, matches decrypted with the skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.cribs_and_gates.heading_cribs
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

HEADINGS = ("A WARNING", "SOME WISDOM", "A KOAN", "AN INSTRUCTION", "PARABLE", "WELCOME", "AN END")


def placements() -> list[tuple[str, int, list[int]]]:
    """Return (heading, segment, plaintext runes) where the word lengths equal the segment's first word lengths."""
    out = []
    for crib in HEADINGS:
        need = [len(w) for w in words(crib)]
        for i in lp.UNSOLVED:
            if [len(w) for w in lp.segments()[i][0][: len(need)]] == need:
                out.append((crib, i, [r for w in words(crib) for r in w]))
    return out


def main() -> None:
    """Look up the key fragments of each heading crib in the streams and decrypt the matches."""
    streams = k1.all_streams()
    total = sum(len(k) for k in streams.values())
    print(f"python {sys.version.split()[0]}; streams {len(streams)}, key positions {total}", flush=True)
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    key = k1.text_streams()["Blake, Book of Urizen :: phi(prime)"]
    ctrl = k1.encipher(plain=plain[3], k=key, off=1234)
    frag = (np.array(ctrl[50:60]) - np.array(plain[3][50:60])) % lp.N
    print(f"control: 10-rune crib at 50 under Urizen phi(prime) at 1234 → offsets {k1.lookup(frag, k=key)[:5]}")
    places = placements()
    print(f"placements: {[(crib, i) for crib, i, _ in places]}", flush=True)
    hits = 0
    for crib, i, p in places:
        c = [r for w in lp.segments()[i][0] for r in w]
        n = len(p)
        print(
            f"   {crib} at segment {i} ({lp.latin(c[:n])}); expected chance matches {2 * total * n * float(lp.N) ** -n:.3g}"
        )
        for sign in (1, -1):
            frag = (sign * (np.array(c[:n]) - np.array(p))) % lp.N
            for name, k in streams.items():
                for off in k1.lookup(frag, k=k):
                    sc, dec = decrypt(c[: d2.HEAD], k=list(k), off=off, sign=sign, model=d2.MODEL)
                    hits += sc >= k1.HIT
                    print(
                        f"      match {name} offset {off} sign {sign:+d}: {sc:.3f} :: {lp.latin(dec[:30])}", flush=True
                    )
    print(f"hits {hits}; placements {len(places)}")


if __name__ == "__main__":
    main()
