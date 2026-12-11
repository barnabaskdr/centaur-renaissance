"""Round #209: keys taken through their prime values, each rune index v replaced by prime(v) mod 29. #008.3's words and
lines with the in-book primers as repeating keys under the skip and F rules, and the named streams with the solved
text as running keys under the skip rule; PRIME_PART i/n slices the repeating keys.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.modular_orbit_keys.prime_value_keys
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

PV = np.array(lp.primes(lp.N)) % lp.N


def repeating(part: str) -> dict[str, list[int]]:
    """Return this part's keyword and primer lists with each rune index mapped to its prime value."""
    kw = k1.keyword_lists() | {w: runes(w) for w in k1.PRIMERS}
    i, n = map(int, part.split("/"))
    return {name: PV[np.array(kw[name])].tolist() for name in sorted(kw)[i::n]}


def running() -> dict[str, np.ndarray]:
    """Return the named streams and the solved text as running keys through prime values."""
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
    out = {name: np.asarray(s, dtype=np.int64) % lp.N for name, s in keydiff.families().items()}
    out["solved text, indices"] = plain
    return {name: PV[k] for name, k in out.items()}


def main() -> None:
    """Search the repeating and running prime-value keys under the skip and F rules and report."""
    part = os.environ.get("PRIME_PART", "0/1")
    rep = repeating(part=part)
    run = running() if part.startswith("0/") else {}
    print(
        f"python {sys.version.split()[0]}; part {part}; repeating keys {len(rep)}; running keys {len(run)}", flush=True
    )
    ctrl = k1.controls()
    with ProcessPoolExecutor(max_workers=12) as pool:
        if run:
            rows = [r for rs in pool.map(k1._work_stream, run.items()) for r in rs]
            k1.report(label="#209 running keys through prime values, skip rule", rows=rows, ctrl=ctrl["K2"])
        rows = [r for rs in pool.map(k1._work_cyclic, rep.items(), chunksize=64) for r in rs]
        k1.report(label=f"#209 repeating keys through prime values, skip rule, part {part}", rows=rows, ctrl=ctrl["K3"])
        rows = [r for rs in pool.map(t21._work_f, rep.items(), chunksize=64) for r in rs]
        k1.report(label=f"#209 repeating keys through prime values, F rule, part {part}", rows=rows, ctrl=ctrl["K3"])


if __name__ == "__main__":
    main()
