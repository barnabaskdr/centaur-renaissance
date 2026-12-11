"""Roadmap #081: pairs of 3301's artefacts combined as keystreams, after the 2013 XOR of two of its files. Each pair,
aligned at the first byte, gives XOR mod 29, XOR with rejection, and the rune sum and both differences, each through
#006.4's prefilter and skip beam on every unsolved head. Shared rule plus trials clause; a planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.named_numeric_streams.artefact_pair_streams
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

WORKERS = 12


@cache
def _model() -> lp.NGram:
    return lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])


def files() -> dict[str, np.ndarray]:
    """Return #006.4's distinct byte files, cut to its span, as byte arrays."""
    out = {}
    for name, b in e4.byte_files().items():
        if not name.startswith("onion byte string"):
            out[name] = np.frombuffer(b[: e4.SPAN + 3 * e4.HEAD], dtype=np.uint8).astype(np.int64)
    return out


def combined(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """Return the five keystreams of one aligned pair."""
    n = min(len(a), len(b))
    x, ra, rb = a[:n] ^ b[:n], a[:n] % lp.N, b[:n] % lp.N
    return {
        "xor mod": x % lp.N,
        "xor reject": x[x < 232] % lp.N,
        "sum": (ra + rb) % lp.N,
        "a - b": (ra - rb) % lp.N,
        "b - a": (rb - ra) % lp.N,
    }


def _work(item: tuple[str, np.ndarray, np.ndarray, list]) -> list[tuple]:
    pair, a, b, heads = item
    rows = []
    for op, k in combined(a=a, b=b).items():
        for i, c, cn in heads:
            real, desc = e4.search(c=c, k=k, model=_model())
            null, _ = e4.search(c=cn, k=k, model=_model())
            rows.append((real, null, f"{pair} :: {op}", i, desc))
    return rows


def control(fs: dict[str, np.ndarray]) -> None:
    """Encipher segment 4 under the wisdom-xor-761.MP3 key with skips and print its score."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    k = combined(a=fs["wisdom"], b=fs["761.MP3"])["xor mod"]
    out, j = [], 1234
    for pr in plain[3][: e4.HEAD]:
        c = (pr + k[j % len(k)]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + k[j % len(k)]) % lp.N
            j += 1
        out.append(int(c))
    sc, _desc = e4.search(c=out, k=k, model=model)
    print(f"control: segment 4 under wisdom xor 761.MP3 at offset 1234 with skips → {sc:.3f}; hit {sc >= e4.HIT}")


def main() -> None:
    """Search every artefact pair's keystreams on the unsolved heads and report the shared rule."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    fs = files()
    pairs = list(combinations(fs, 2))
    print(f"python {sys.version.split()[0]}; files {len(fs)}; pairs {len(pairs)}; keystreams {5 * len(pairs)}")
    control(fs=fs)
    heads = []
    for i in lp.UNSOLVED:
        c = [r for w in segs[i][0] for r in w][: e4.HEAD]
        if len(c) == e4.HEAD:
            heads.append((i, c, dshuffle(c=np.array(c), rng=rng)))
    items = [(f"{p} ⊕ {q}", fs[p], fs[q], heads) for p, q in pairs]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = [r for rs in pool.map(_work, items) for r in rs]
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    print(
        f"searches {len(rows)}: real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= e4.HIT).sum())}, null hits {int((null >= e4.HIT).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
