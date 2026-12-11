"""Round #323: key = one solved-page stream read backwards from the segment's end plus or minus another read forwards
(DIVINITY, FIRFUMFERENFE, φ(p)), decrypted directly on the eight heads, Atbash or not, against permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.opposite_direction_pages
"""

import itertools
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

STREAMS = {"DIVINITY": runes("DIVINITY"), "FIRFUMFERENFE": runes("FIRFUMFERENFE"), "phi(p)": []}
PHI = (P - 1) % lp.N
SEGS = lp.segments()
CHUNK = 20_000


def stream(name: str, n: int) -> np.ndarray:
    """Return the named solved-page stream, or the φ(p) stream, cycled to n runes."""
    return PHI[:n] if name == "phi(p)" else np.resize(np.array(STREAMS[name]), n)


def offsets(a: str, b: str, name: str) -> int:
    """Return how many start offsets to try for a stream, by its name."""
    if name != "phi(p)":
        return len(STREAMS[name])
    return 100 if a == b == "phi(p)" else 1000


def keys(seg_len: int):
    """Yield each reversed-plus-forward key family as a matrix of keys over the head length."""
    j = np.arange(d2.HEAD)
    for a, b in itertools.product(STREAMS, repeat=2):
        na, nb = offsets(a=a, b=b, name=a), offsets(a=a, b=b, name=b)
        sa, sb = stream(name=a, n=na + seg_len), stream(name=b, n=nb + d2.HEAD)
        ka = sa[np.arange(na)[:, None] + (seg_len - 1 - j)[None, :]]
        kb = sb[np.arange(nb)[:, None] + j[None, :]]
        for s in (1, -1):
            yield (
                f"{a} reversed {'+' if s > 0 else '-'} {b}",
                (ka[:, None, :] + s * kb[None, :, :]).reshape(-1, d2.HEAD),
            )


def best(c: list[int], seg_len: int, model: lp.NGram) -> tuple[float, str]:
    """Decrypt the head under every key, sign and Atbash choice and return the best score."""
    out, cc = (-99.0, ""), np.array(c)
    for name, k in keys(seg_len=seg_len):
        for sign, atbash in itertools.product((1, -1), (False, True)):
            for lo in range(0, len(k), CHUNK):
                d = (cc[None, :] - sign * k[lo : lo + CHUNK]) % lp.N
                d = 28 - d if atbash else d
                sc = model.score_batch(d)
                j = int(np.argmax(sc))
                if sc[j] > out[0]:
                    desc = f"{name} sign {sign:+d} atbash {atbash} index {lo + j} :: {lp.latin(d[j][:30].tolist())}"
                    out = (float(sc[j]), desc)
    return out


def main() -> None:
    """Plant a control, then score every head and its permuted copy under all key pairs and report."""
    p, n4 = np.array(PLAIN[3][: d2.HEAD]), len(PLAIN[3])
    j = np.arange(d2.HEAD)
    div = np.array(STREAMS["DIVINITY"])
    plant = (p + div[(3 + n4 - 1 - j) % 8] + PHI[j]) % lp.N
    ctrl = best(c=plant.tolist(), seg_len=n4, model=HELD)[0]
    print(f"python {sys.version.split()[0]}; control {ctrl:.3f}", flush=True)
    rows = []
    for i, ci, cn in d2.CIPHERS:
        n = sum(len(w) for w in SEGS[i][0])
        if n + 1000 > len(PHI):
            raise ValueError(f"segment {i} length {n} exceeds the stream")
        r, nl = best(c=list(ci), seg_len=n, model=d2.MODEL), best(c=list(cn), seg_len=n, model=d2.MODEL)
        rows.append((r[0], nl[0], "opposite passes", i, r[1]))
        print(f"   segment {i} (length {n}): {r[0]:.3f} null {nl[0]:.3f}", flush=True)
    k1.report(label=f"#323 opposite-direction key pairs ({len(rows)} heads)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
