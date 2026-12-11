"""Round #230: in-book keys added in Latin or Elder Futhark rune order, with both alphabets, the plaintext's or the
ciphertext's mixed, run as addition in the transformed space; #008.5's cyclic and #008.2's stream searches under the
skip rule, nulls permuted in that space, one planted control per variant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.alphabet_and_transposition.futhark_latin_order
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle
from liber_primus.keysearch.sign_rules import positional_sign_rules as r229

ORDERS = {
    "Latin": np.argsort(np.argsort(lp.LATIN)),
    "Elder Futhark": np.array([*range(22), 23, 22, *range(24, lp.N)]),
}
FORMS = ("both mixed", "plaintext mixed", "ciphertext mixed")
VARIANTS = [(o, f) for o in ORDERS for f in FORMS]
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
# ORDER_PART i picks the ordering and form this process runs
ORDER, FORM = VARIANTS[int(os.environ.get("ORDER_PART", "0"))]
SIGMA = ORDERS[ORDER]
INV = np.argsort(SIGMA)
MIX_P, MIX_C = FORM != "ciphertext mixed", FORM != "plaintext mixed"


def space(p: list[int]) -> list[int]:
    """Return a rune list mapped into the transformed alphabet when the plaintext is mixed."""
    return [int(x) for x in SIGMA[p]] if MIX_P else list(p)


MODEL = lp.NGram([space(p=s) for s in PLAIN])
HELD = lp.NGram([space(p=s) for n, s in enumerate(PLAIN) if n != 3])
_rng = np.random.default_rng(seed=230)
CIPHERS = [
    (i, cs, dshuffle(np.array(cs), rng=_rng))
    for i, c, _ in d2.CIPHERS
    for cs in [[int(x) for x in SIGMA[c]] if MIX_C else list(c)]
]


def shown(p: tuple) -> str:
    """Return the first 30 runes of a decrypt as Latin text in the original alphabet."""
    return lp.latin([int(INV[x]) if MIX_P else x for x in p[:30]])


def cyclic(c: list[int], k: list[int], model: lp.NGram) -> tuple[float, str]:
    """Search a key list cyclically at every offset with the prefilter and the skip beam."""
    kk = np.array(k)
    idx = (np.arange(len(kk))[:, None] + np.arange(k1.PRE)[None, :]) % len(kk)
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[: k1.PRE])[None, :] - sign * kk[idx]) % lp.N)
        for off in np.argsort(-pre)[: k1.KW_TOP]:
            sc, p = decrypt(c, k=k, off=int(off), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {int(off)} :: {shown(p=p)}")
    return best


def stream(c: list[int], k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Search windows of a long key stream with the prefilter and the skip beam."""
    win = np.lib.stride_tricks.sliding_window_view(k, e4.PRE)[: min(e4.SPAN, len(k) - e4.PRE)]
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[: e4.PRE])[None, :] - sign * win) % lp.N)
        for off in np.argsort(-pre)[: e4.TOP]:
            sc, p = decrypt(c, k=list(k), off=int(off), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {int(off)} :: {shown(p=p)}")
    return best


def _work(item: tuple[str, list[int] | np.ndarray]) -> list[tuple]:
    name, k = item
    rows = []
    for i, c, cn in CIPHERS:
        if isinstance(k, np.ndarray):
            (real, desc), (null, _) = stream(c=c, k=k, model=MODEL), stream(c=cn, k=k, model=MODEL)
        else:
            (real, desc), (null, _) = cyclic(c=c, k=k, model=MODEL), cyclic(c=cn, k=k, model=MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def main() -> None:
    """Run the planted control, then the cyclic and stream searches on the heads and nulls."""
    keys: dict[str, list[int] | np.ndarray] = k1.keyword_lists() | {w: runes(w) for w in k1.PRIMERS}
    keys |= k1.number_lists()
    keys |= {"phi(prime) stream": (r229.PRIMES - 1) % lp.N, "prime stream": r229.PRIMES % lp.N}
    print(f"python {sys.version.split()[0]}; {ORDER} order, {FORM}; sigma {SIGMA.tolist()}; keys {len(keys)}")
    k5 = k1.number_lists()["KNOW THIS squares summed"]
    c = k1.encipher(plain=space(p=PLAIN[3][: d2.HEAD]), k=np.array(k5), off=7)
    ctrl = cyclic(c=c, k=k5, model=HELD)
    print(f"control: {ctrl[0]:.3f} {ctrl[1]}", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, keys.items(), chunksize=16) for r in rs]
    k1.report(label=f"#230 {ORDER} order, {FORM}, skip rule ({len(keys)} keys)", rows=rows, ctrl=ctrl[0])


if __name__ == "__main__":
    main()
