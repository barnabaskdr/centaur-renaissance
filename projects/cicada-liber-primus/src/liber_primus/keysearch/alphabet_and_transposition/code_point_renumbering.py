"""Round #319: runes renumbered by Unicode code point, then φ(p), p and the primers as running keys through #304's
prefilter and skip beam under a relabelled trigram model; decrypt text is printed in code-point labels.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.alphabet_and_transposition.code_point_renumbering
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN, search
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

SIGMA = np.argsort(np.argsort([ord(r) for r in lp.RUNES]))
KEYS = {"phi(p)": (P - 1) % lp.N, "p": P % lp.N} | {
    w: np.resize(SIGMA[runes(w)], 5600).astype(np.int64) for w in k1.PRIMERS
}
RELABELLED = [SIGMA[s].tolist() for s in PLAIN]
MODEL = lp.NGram(RELABELLED)
HELD = lp.NGram([s for n, s in enumerate(RELABELLED) if n != 3])


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real = search(c=SIGMA[c].tolist(), keys=KEYS, model=MODEL)
    null = search(c=SIGMA[cn].tolist(), keys=KEYS, model=MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted control and the code-point renumbering search on the heads and copies."""
    name = "phi(p)"
    plant = k1.encipher(plain=RELABELLED[3][: d2.HEAD], k=KEYS[name][1234:], off=0)
    ctrl = search(c=plant, keys={name: KEYS[name]}, model=HELD)[f"{name}, sign +1"][0]
    print(f"python {sys.version.split()[0]}; sigma {SIGMA.tolist()}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, list(c), list(cn)) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#319 code-point rune order, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
