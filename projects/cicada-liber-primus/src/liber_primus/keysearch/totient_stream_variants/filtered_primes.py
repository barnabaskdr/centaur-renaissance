"""Round #296: p - 1 and p mod 29 over filtered primes (emirps, Sophie Germain, 1 and 3 mod 4, prime-indexed, twins) as
the key; a 30-rune prefilter then the skip beam on the eight heads beside permuted copies, with a planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.filtered_primes
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prime_digit_expansions.mersenne_digits import _work, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

NEED = 5000 + 2 * d2.HEAD + 400
_SIEVE = np.ones(10_000_000, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 3163):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
_P = np.flatnonzero(_SIEVE).tolist()
_S = set(_P)
FILTERS = {
    "emirps": [p for p in _P if (r := int(str(p)[::-1])) != p and r in _S],
    "Sophie Germain": [p for p in _P if 2 * p + 1 in _S],
    "1 mod 4": [p for p in _P if p % 4 == 1],
    "3 mod 4": [p for p in _P if p % 4 == 3],
    "prime-indexed": [_P[q - 1] for q in _P if q <= len(_P)],
    "twins": [p for p in _P if p - 2 in _S or p + 2 in _S],
}
STREAMS = {}
for _name, _ps in FILTERS.items():
    STREAMS[f"{_name}, p-1"] = np.array([(p - 1) % lp.N for p in _ps[:NEED]], dtype=np.int64)
    STREAMS[f"{_name}, p"] = np.array([p % lp.N for p in _ps[:NEED]], dtype=np.int64)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def main() -> None:
    """Plant an emirp control, then search every head and permuted copy over a pool."""
    short = {k: len(v) for k, v in STREAMS.items() if len(v) < NEED}
    k = STREAMS["emirps, p-1"][600:]
    ctrl_keys = {"emirps, p-1": STREAMS["emirps, p-1"]}
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), keys=ctrl_keys, model=HELD)
    ctrl_sc = ctrl["emirps, p-1, sign +1"][0]
    print(f"python {sys.version.split()[0]}; streams {len(STREAMS)}; short {short}; control {ctrl_sc:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, STREAMS) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#296 filtered prime streams, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl_sc)


if __name__ == "__main__":
    main()
