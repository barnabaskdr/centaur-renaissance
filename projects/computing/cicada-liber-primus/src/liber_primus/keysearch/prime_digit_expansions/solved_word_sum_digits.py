"""Round #310: the solved words' Gematria sums, or their running sums, written in base 29 and concatenated in book
order either digit order, as a running key through #304's prefilter and skip beam on the eight heads and copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.solved_word_sum_digits
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prime_digit_expansions.primes_in_base_numerals import numeral
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, _work, search

PV = lp.primes(lp.N)
SUMS = [sum(PV[r] for r in w) for ws in lp.plain_segments() for w in ws]


def streams() -> dict[str, np.ndarray]:
    """Return the base-29 digit key streams of word sums and running sums in either order."""
    out = {}
    for name, xs in (("word sums", SUMS), ("running word sums", list(itertools.accumulate(SUMS)))):
        out[f"{name}, most significant first"] = np.array([d for x in xs for d in numeral(x)], dtype=np.int64)
        out[f"{name}, least significant first"] = np.array([d for x in xs for d in numeral(x)[::-1]], dtype=np.int64)
    return out


def main() -> None:
    """Run the planted control, then search the heads and permuted copies and report."""
    keys = streams()
    name = "word sums, most significant first"
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys[name][500:], off=0)
    ctrl = search(c=plant, keys={name: keys[name]}, model=HELD)[f"{name}, sign +1"][0]
    sizes = ", ".join(f"{k} {len(v)}" for k, v in keys.items())
    print(f"python {sys.version.split()[0]}; words {len(SUMS)}; {sizes}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#310 solved word sums as base-29 digits, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
