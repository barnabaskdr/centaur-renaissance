"""Round #281: the base-29 expansion of a/3301 and a/1033 for every numerator as the key, a 30-rune prefilter then the
skip beam on the eight heads beside permuted copies, with a planted 761/3301 control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.base_expansion_fractions
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

PRE, TOP, MODULI = 30, 8, (3301, 1033)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def digits(m: int, a: np.ndarray, length: int) -> np.ndarray:
    """Return the first LENGTH base-29 digits of each fraction a/M as an int64 array."""
    r, out = a.astype(np.int64), []
    for _ in range(length):
        out.append(lp.N * r // m)
        r = lp.N * r % m
    return np.stack(out, axis=-1)


def search(c: list[int], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Prefilter every numerator at both signs per modulus, then decrypt the best and return scores."""
    out = {}
    for m in MODULI:
        nums = np.arange(1, m)
        for sign in (1, -1):
            pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * digits(m, nums, PRE)) % lp.N)
            best = (-99.0, "")
            for j in np.argpartition(-pre, TOP)[:TOP]:
                sc, p = decrypt(c, k=digits(m, nums[j : j + 1], len(c) + 400)[0], off=0, sign=sign, model=model)
                if sc > best[0]:
                    best = (sc, f"a {int(nums[j])} :: {lp.latin(p[:30])}")
            out[f"a/{m}, sign {sign:+d}"] = best
    return out


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real, null = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted 761/3301 control, then search the heads and permuted copies and report."""
    k = digits(3301, np.array([761]), d2.HEAD + 400)[0]
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), model=HELD)["a/3301, sign +1"][0]
    print(f"python {sys.version.split()[0]}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, d2.CIPHERS) for r in rs]
    k1.report(label=f"#281 base-29 fraction digits, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
