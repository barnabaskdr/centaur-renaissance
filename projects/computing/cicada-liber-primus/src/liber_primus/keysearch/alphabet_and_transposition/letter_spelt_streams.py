"""Round #242: #008.2's text streams and #008.5's number lists rerun under the skip rule on the 200-rune heads, scored
by a trigram model of the solved plaintext respelt one rune per letter, beside permuted copies, with K2 and K5
plants under that spelling.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.alphabet_and_transposition.letter_spelt_streams
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1


def respell(runes: list[int]) -> list[int]:
    """Return the runes respelt as one rune per Latin letter of their transliteration."""
    return [lp.LATIN.index(ch) for r in runes for ch in lp.LATIN[r]]


PLAIN = [respell(runes=[r for w in ws for r in w]) for ws in lp.plain_segments()]
MODEL = lp.NGram(PLAIN)
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def _work(item: tuple[str, str, np.ndarray | list[int]]) -> list[tuple]:
    _, name, k = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        if isinstance(k, np.ndarray):
            (real, desc), (null, _) = e4.search(c=c, k=k, model=MODEL), e4.search(c=cn, k=k, model=MODEL)
        else:
            (real, desc), (null, _) = k1.cyclic_search(c=c, k=k, model=MODEL), k1.cyclic_search(c=cn, k=k, model=MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def main() -> None:
    """Run the K2 and K5 plants, then the respelt-model search on the heads and copies."""
    p = PLAIN[3][: d2.HEAD]
    k2 = k1.text_streams()["Blake, Book of Urizen :: phi(prime)"]
    k5 = k1.number_lists()["KNOW THIS squares summed"]
    ctrl = {
        "K2": e4.search(c=k1.encipher(plain=p, k=k2, off=4000), k=k2, model=HELD)[0],
        "K5": k1.cyclic_search(c=k1.encipher(plain=p, k=np.array(k5), off=7), k=k5, model=HELD)[0],
    }
    print(
        f"python {sys.version.split()[0]}; respelt plaintext runes {sum(map(len, PLAIN))}; controls {ctrl}", flush=True
    )
    jobs: list[tuple[str, str, np.ndarray | list[int]]] = [
        ("stream", n, k) for n, k in sorted(k1.text_streams().items())
    ]
    jobs += [("cyclic", n, k) for n, k in sorted(k1.number_lists().items())]
    # LETTERSPELT_PART i/n runs every nth job from i, for parts under 30 minutes
    i, n = map(int, os.environ.get("LETTERSPELT_PART", "0/1").split("/"))
    part = jobs[i::n]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, part))
    for kind, c in (("stream", ctrl["K2"]), ("cyclic", ctrl["K5"])):
        rs = [r for job, rr in zip(part, rows, strict=True) if job[0] == kind for r in rr]
        k1.report(label=f"#242 letter-by-letter model, {kind} keys, part {i}/{n} ({len(rs)} searches)", rows=rs, ctrl=c)


if __name__ == "__main__":
    main()
