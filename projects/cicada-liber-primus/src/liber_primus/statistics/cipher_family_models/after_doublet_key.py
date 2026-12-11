"""Round #417: a key multiplied by the last cipher step, c_i = p_i + k_i (c_(i-1) - c_(i-2)). A doublet zeroes the next
key, so the rune after each doublet is clear plaintext: its counts must follow English, whatever k is.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.after_doublet_key
"""

import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS, units

NULLS = 100_000


def main() -> None:
    """Score the runes after doublets against English and a null line, then check plants."""
    rng = np.random.default_rng(417)
    plain = np.array([r for s in lp.plain_segments() for w in s for r in w])
    f = (np.bincount(plain, minlength=lp.N) + 1.0) / (len(plain) + lp.N)
    llr = np.log2(f * lp.N)
    segs = [np.array(units(TEXTS[i])[0]) for i in lp.UNSOLVED]
    after = np.concatenate([s[2:][s[1:-1] == s[:-2]] for s in segs])
    pool = np.concatenate(segs)
    print(f"python {sys.version.split()[0]}; doublets with a next rune {len(after)}", flush=True)
    null = llr[rng.choice(pool, (NULLS, len(after)))].mean(axis=1)
    line = float(np.quantile(null, 0.999))
    plants = llr[rng.choice(plain, (1000, len(after)))].mean(axis=1)
    print(f"line {line:.4f}; plants above it {(plants >= line).mean():.3f}; plant mean {plants.mean():.4f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    v = float(llr[after].mean())
    print(f"real {v:.4f}; null mean {null.mean():.4f}; p {(null >= v).mean():.4f}", flush=True)
    print(f"counts {np.bincount(after, minlength=lp.N).tolist()}", flush=True)


if __name__ == "__main__":
    main()
