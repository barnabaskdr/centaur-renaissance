"""Round #332: each unsolved stream with the second rune of every doublet deleted, cut to 200 runes, searched with
φ(p_n) and p_n mod 29 by #304's prefilter and skip beam, beside difference-permuted copies, with a duplicated plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.second_doublet_rune_deleted
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, _work, search
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P


def dedouble(s: list[int]) -> list[int]:
    """Return the stream with the second rune of each doublet deleted."""
    return [x for j, x in enumerate(s) if not j or x != s[j - 1]]


def main() -> None:
    """Run the duplicated plant, then the search on the de-doubled streams and permuted copies."""
    rng = np.random.default_rng(332)
    keys = {"phi(p_n)": (P - 1) % lp.N, "p_n": P % lp.N}
    c = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys["phi(p_n)"], off=1234)
    dup = [y for j, x in enumerate(c) for y in ([x, x] if j % 50 == 49 else [x])]
    ctrl = search(c=dedouble(s=dup)[: d2.HEAD], keys={"phi(p_n)": keys["phi(p_n)"][1234:]}, model=HELD)
    ctrl = ctrl["phi(p_n), sign +1"][0]
    items, removed = [], 0
    for i in lp.UNSOLVED:
        s = [r for w in lp.segments()[i][0] for r in w]
        d = dedouble(s=s)
        removed += len(s) - len(d)
        if len(d) >= d2.HEAD:
            items.append((i, d[: d2.HEAD], list(dshuffle(np.array(d[: d2.HEAD]), rng=rng)), keys))
    print(f"python {sys.version.split()[0]}; doublets removed {removed}; heads {len(items)}; control {ctrl:.3f}")
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, items) for r in rs]
    k1.report(label=f"#332 page 56's streams on de-duplicated heads ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
