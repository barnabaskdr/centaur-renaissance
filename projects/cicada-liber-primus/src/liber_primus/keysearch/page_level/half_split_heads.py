"""Round #253: each unsolved segment split into halves by word and by sentence parity, each half's 200-rune head
through #008.2's stream search with the nine named streams beside its difference-permuted copy, with a word-
interleaved planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.half_split_heads
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.key_difference import families
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.prime_numerology.cipher_unit_prime_sums import BREAKS

PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
STREAMS = {name: np.array(v, dtype=np.int64) % lp.N for name, v in families().items()}


def halves() -> dict[str, list[int]]:
    """Return the 200-rune head of each word-parity and sentence-parity half of each unsolved segment."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    raw = text[text.index("\n\n", text.index("Page")) :].split("$")[:-1]
    segs = lp.segments()
    out = {}
    for i in lp.UNSOLVED:
        ws = segs[i][0]
        sents = [[lp.IDX[c] for c in s if c in lp.IDX] for s in re.split(BREAKS["sentences"], raw[i] + "$")]
        sents = [s for s in sents if s]
        for unit, parts in (("word", ws), ("sentence", sents)):
            for parity in (0, 1):
                h = [r for p in parts[parity::2] for r in p]
                if len(h) >= d2.HEAD:
                    out[f"segment {i} {unit} half {parity}"] = h[: d2.HEAD]
    return out


def _work(item: tuple[str, list[int], list[int], str]) -> tuple:
    name, c, cn, stream = item
    real, desc = e4.search(c=c, k=STREAMS[stream], model=d2.MODEL)
    null, _ = e4.search(c=cn, k=STREAMS[stream], model=d2.MODEL)
    return real, null, f"{stream} | {name}", 0, desc


def control() -> float:
    """Plant the phi(primes) key on every other word of an interleaved segment and return its score."""
    k = STREAMS["phi(primes)"]
    flat = k1.encipher(plain=PLAIN[3], k=k, off=0)
    lens = [len(w) for w in lp.plain_segments()[3]]
    planted = np.split(np.array(flat), np.cumsum(lens)[:-1])
    other = lp.segments()[lp.UNSOLVED[0]][0]
    merged = [w for pair in zip(other, planted, strict=False) for w in pair]
    odd = [int(r) for w in merged[1::2] for r in w][: d2.HEAD]
    return e4.search(c=odd, k=k, model=HELD)[0]


def main() -> None:
    """Search every half head under the nine named streams beside permuted copies and report."""
    rng = np.random.default_rng(253)
    hs = halves()
    ctrl = control()
    print(f"python {sys.version.split()[0]}; halves {len(hs)}; streams {len(STREAMS)}; control {ctrl:.3f}", flush=True)
    jobs = []
    for name, c in hs.items():
        cn = [int(x) for x in dshuffle(np.array(c), rng=rng)]
        jobs += [(name, c, cn, s) for s in STREAMS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, jobs, chunksize=4))
    k1.report(label=f"#253 interleaved halves, skip rule ({len(jobs)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
