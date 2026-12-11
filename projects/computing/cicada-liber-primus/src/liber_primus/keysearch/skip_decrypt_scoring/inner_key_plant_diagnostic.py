"""Round #353's diagnostic: how much of #352's DIVINITY plant #334's skip decoder recovers at the true key, and the
plant's per-period rune column IoC there, against the plaintext's own IoC.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.inner_key_plant_diagnostic
"""

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.skip_decrypt_scoring.inner_key_column_ioc import PERIODS, plant
from liber_primus.keysearch.skip_decrypt_scoring.inner_key_zscore import iocs
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.keysearch.skip_decrypt_scoring.skip_decrypt_head_scan import scan


def main() -> None:
    """Print the match share and per-period column IoC at the plant's true key."""
    _, dec = scan(c=plant(), k=keys()["phi(p_n)"])
    dec = np.asarray(dec)
    word = runes("DIVINITY")
    p = [r for w in lp.plain_segments()[3] for r in w][: d2.HEAD]
    inner = np.array([(x + word[j % len(word)]) % lp.N for j, x in enumerate(p)])
    m = dec[1234] == inner
    v = iocs(dec=dec)[1234] * lp.N
    print(f"match share at the true key {m.mean():.3f}; first mismatch at rune {int(np.argmin(m))}")
    print(f"plaintext IoC {lp.ioc(np.array(p)):.3f}; true-key period 8 column IoC x29 {v[6]:.3f}")
    print("   per period " + ", ".join(f"{q}: {x:.2f}" for q, x in zip(PERIODS, v, strict=True)))


if __name__ == "__main__":
    main()
