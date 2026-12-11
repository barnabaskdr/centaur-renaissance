"""Round #284: the φ(prime) stream laid in rows of width 2-60 and read down the columns as the key, every offset to
999; a 30-rune prefilter then the skip beam on the eight heads beside permuted copies, with a planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.row_column_reading
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

PRE, TOP, WIDTHS, OFFSETS = 30, 8, range(2, 61), 1000
PHI = np.array([(p - 1) % lp.N for p in lp.primes(14_000)], dtype=np.int64)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
SEGLEN = {i: sum(map(len, lp.segments()[i][0])) for i in lp.UNSOLVED}


def index(w: int, t: int, length: int) -> np.ndarray:
    """Return the key indices of the column-wise reading of rows of width w."""
    h = math.ceil(1.05 * t / w)
    j = np.arange(length)
    jb = j % (h * w)
    return j // (h * w) * h * w + jb % h * w + jb // h


def search(c: list[int], t: int, model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Prefilter every width and offset, then skip-decode the top candidates at both signs."""
    out, offs = {}, np.arange(OFFSETS)[:, None]
    keys = np.concatenate([PHI[offs + index(w=w, t=t, length=PRE)[None, :]] for w in WIDTHS])
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * keys) % lp.N)
        best = (-99.0, "")
        for j in np.argpartition(-pre, TOP)[:TOP]:
            w, o = WIDTHS[int(j) // OFFSETS], int(j) % OFFSETS
            sc, p = decrypt(c, k=PHI[o + index(w=w, t=t, length=len(c) + 400)], off=0, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"width {w} offset {o} :: {lp.latin(p[:30])}")
        out[f"sign {sign:+d}"] = best
    return out


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real, null = search(c=c, t=SEGLEN[i], model=d2.MODEL), search(c=cn, t=SEGLEN[i], model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant a width-29 control, then search every head and permuted copy over a pool."""
    k = PHI[101 + index(w=29, t=d2.HEAD, length=d2.HEAD + 400)]
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), t=d2.HEAD, model=HELD)["sign +1"][0]
    print(f"python {sys.version.split()[0]}; segment lengths {SEGLEN}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, d2.CIPHERS) for r in rs]
    k1.report(label=f"#284 φ(prime) read by columns, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
