"""Roadmap #023.1: a substitution-blind test of every #008.2, #008.3 and #008.5 key. Under c = σ(p) + key with the skip
rule, c − key needs no model and its IoC ignores σ; each family's best IoC is compared with permuted nulls and
controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.substitution_blind_test
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

N = lp.N
HEAD = 400
CONTROLS = 20
OFF = 4000
_rng = np.random.default_rng(3301)
_segs = lp.segments()
HEADS = [
    (i, c[:HEAD], np.array(dshuffle(np.array(c[:HEAD]), rng=_rng)))
    for i in lp.UNSOLVED
    if len(c := [r for w in _segs[i][0] for r in w]) >= HEAD
]


def blind(c: np.ndarray, *, keys: np.ndarray, offs: np.ndarray, sign: int) -> np.ndarray:
    """Decrypt c under each (key row, offset) with the skip rule taken wherever c(i) matches a skipped encipherment."""
    rows = np.arange(len(offs))
    j = offs.copy()
    width = keys.shape[1]
    y = np.empty((len(offs), len(c)), np.int8)
    for i in range(len(c)):
        kj = keys[rows, j % width]
        if i:
            skip = c[i] == (c[i - 1] - sign * kj + sign * keys[rows, (j + 1) % width]) % N
            j = np.where(skip, j + 1, j)
            kj = keys[rows, j % width]
        y[:, i] = (c[i] - sign * kj) % N
        j = j + 1
    return y


def ioc_rows(y: np.ndarray) -> np.ndarray:
    """Return the index of coincidence of each row of a matrix of rune values."""
    counts = np.stack([(y == r).sum(axis=1) for r in range(N)], axis=1).astype(float)
    n = y.shape[1]
    return (counts * (counts - 1)).sum(axis=1) / (n * (n - 1)) * N


def best(c: np.ndarray, keys: np.ndarray, offs: np.ndarray, kidx: np.ndarray) -> tuple[float, int, int]:
    """Return the best IoC over both signs, with the key row and offset reaching it."""
    out = (0.0, -1, -1)
    for sign in (1, -1):
        v = ioc_rows(blind(c=c, keys=keys[kidx], offs=offs, sign=sign))
        b = int(np.argmax(v))
        if v[b] > out[0]:
            out = (float(v[b]), int(kidx[b]), int(offs[b]))
    return out


def _stream(item: tuple[str, np.ndarray]) -> list[tuple]:
    name, k = item
    n = min(e4.SPAN, len(k) - 2 * HEAD - 2)
    if n <= 0:
        return []
    keys, offs, kidx = k[None, :], np.arange(n), np.zeros(n, int)
    return [(best(np.array(c), keys, offs, kidx)[0], best(cn, keys, offs, kidx)[0], name, i) for i, c, cn in HEADS]


def _cyclic(item: tuple[int, list[tuple[str, list[int]]]]) -> list[tuple]:
    width, group = item
    keys = np.array([k for _, k in group])
    kidx = np.repeat(np.arange(len(keys)), width)
    offs = np.tile(np.arange(width), len(keys))
    rows = []
    for i, c, cn in HEADS:
        real, row, _ = best(np.array(c), keys, offs, kidx)
        null, _, _ = best(cn, keys, offs, kidx)
        rows.append((real, null, group[row][0], i))
    return rows


def controls() -> np.ndarray:
    """Return the best IoCs of planted controls enciphered under random substitutions."""
    rng = np.random.default_rng(7)
    plain = [r for w in lp.plain_segments()[3] for r in w][:HEAD]
    k = k1.text_streams()["Blake, Book of Urizen :: phi(prime)"]
    out = []
    for _ in range(CONTROLS):
        sigma = rng.permutation(N)
        c = np.array(k1.encipher(plain=[int(sigma[r]) for r in plain], k=k, off=OFF))
        offs = np.arange(min(e4.SPAN, len(k) - 2 * HEAD - 2))  # the span a real #008.2 search covers
        out.append(best(c=c, keys=k[None, :], offs=offs, kidx=np.zeros(len(offs), int))[0])
    return np.array(out)


def summary(label: str, rows: list[tuple], floor: float) -> None:
    """Print the real and null maxima and the hits above the control floor for one family."""
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    hits = int(((real >= floor) & (real > null.max())).sum())
    top = max(rows, key=lambda r: r[0])
    print(
        f"AB1 {label}: searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}; hits {hits}; "
        f"best {top[2][:60]} | segment {top[3]}",
        flush=True,
    )


def main() -> None:
    """Run the controls, then the substitution-blind IoC test on every key family."""
    ctrl = controls()
    floor = float(np.percentile(ctrl, 5))
    print(
        f"python {sys.version.split()[0]}; heads {[i for i, _, _ in HEADS]} of {HEAD} runes; controls under "
        f"{CONTROLS} random substitutions: IoC {ctrl.min():.3f}-{ctrl.max():.3f}, 5th percentile {floor:.3f}"
    )
    k3 = {**k1.keyword_lists(), **{n: list(k) for n, k in k1.number_lists().items()}}
    groups: dict[int, list[tuple[str, list[int]]]] = {}
    for name, k in k3.items():
        groups.setdefault(len(k), []).append((name, list(k)))
    chunks = [(w, g[s : s + 200]) for w, g in sorted(groups.items()) for s in range(0, len(g), 200)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for rs in pool.map(_cyclic, chunks) for r in rs]
        summary(label=f"K3 keywords and lines with K5 numbers ({len(k3)} keys)", rows=rows, floor=floor)
        rows = [r for rs in pool.map(_stream, k1.text_streams().items()) for r in rs]
        summary(label=f"K2 text streams ({len(k1.text_streams())}), every offset", rows=rows, floor=floor)
    print(f"   power: controls' 5th percentile {floor:.3f} against the null maxima above")


if __name__ == "__main__":
    main()
