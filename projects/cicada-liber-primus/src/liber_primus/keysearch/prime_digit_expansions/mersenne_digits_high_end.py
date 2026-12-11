"""Round #292: #290's Mersenne-digit search re-run with the computation check comparing the high end above the units
digit, where 2^p and 2^p − 1 differ; the search, null, control and decision rule are #290's.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.mersenne_digits_high_end
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.prime_digit_expansions.mersenne_digits import (
    DIGITS,
    EXPONENTS,
    HELD,
    PLAIN,
    _work,
    base29,
    high,
    low,
    search,
)
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1


def main() -> None:
    """Check the digit computation, run the planted control, then search the Mersenne digit streams."""
    check = True
    for p in (521, 607, 1279):
        exact = base29(2**p - 1, length=10_000)
        n = len(np.trim_zeros(exact, "b"))
        check &= low(p, n) == exact[:n] and high(p, n)[:-1] == exact[:n][::-1][:-1]
    keys = {}
    for p in EXPONENTS:
        keys[f"2^{p}-1 low end"] = np.array(low(p, DIGITS), dtype=np.int64)
        keys[f"2^{p}-1 high end"] = np.array(high(p, DIGITS), dtype=np.int64)
    k = keys["2^43112609-1 low end"][1234:]
    ctrl_keys = {"2^43112609-1 low end": keys["2^43112609-1 low end"]}
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), keys=ctrl_keys, model=HELD)
    ctrl_sc = ctrl["2^43112609-1 low end, sign +1"][0]
    print(f"python {sys.version.split()[0]}; digit check {check}; control {ctrl_sc:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#292 Mersenne prime digits, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl_sc)


if __name__ == "__main__":
    main()
