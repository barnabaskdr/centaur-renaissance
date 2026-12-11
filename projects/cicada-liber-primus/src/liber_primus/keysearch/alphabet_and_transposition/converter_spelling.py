"""Round #228: phrase keys as 3301's converter may have spelt them, the C rune (C, K, Q) as F, or V or Z as F, through
#008.5's cyclic search under the skip rule, with #207's K5 control; CONVERTER_PART i/n splits by key name.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.alphabet_and_transposition.converter_spelling
"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

C, F = lp.LATIN.index("C"), 0


def keys() -> dict[str, list[int]]:
    """Return each phrase key that a converter mapping changes, under that mapping."""
    out: dict[str, list[int]] = {}
    for name, k in (k1.keyword_lists() | {w: runes(w) for w in k1.PRIMERS}).items():
        if C in k:
            out[f"{name} (C as F)"] = [F if r == C else r for r in k]
    phrases = [*k1.PRIMERS, *k1.PHRASES, *(s.upper() for s in k1._koan().split(". "))]
    for p in phrases:
        letters = re.sub(r"[^A-Z]", "", p.upper())
        for ch in "VZ":
            if ch in letters:
                out.setdefault(f"phrase {letters} ({ch} as F)", runes(letters.replace(ch, "F")))
        if letters and C in runes(letters):
            out.setdefault(f"phrase {letters} (C as F)", [F if r == C else r for r in runes(letters)])
    return out


def main() -> None:
    """Run the K5 control, then the cyclic search over the converter spellings of a part of the keys."""
    ks = keys()
    i, n = map(int, os.environ.get("CONVERTER_PART", "0/1").split("/"))
    part = {name: ks[name] for name in sorted(ks)[i::n]}
    print(f"python {sys.version.split()[0]}; keys {len(ks)}; part {i}/{n}: {len(part)}", flush=True)
    ctrl = k1.controls()["K5"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, part.items(), chunksize=16) for r in rs]
    k1.report(label=f"#228 converter-mapped phrase keys, skip rule, part {i}/{n} ({len(part)})", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
