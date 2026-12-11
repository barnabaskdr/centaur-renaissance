"""Roadmap #025.1: round #024.4's branching skip decoder, vectorised over key offsets, searched over every #008.2,
#008.3 and #008.5 key on the unsolved heads, blind to any substitution before the key. A 100-rune pass keeps each
batch's top 1% for the 400-rune pass; planted controls go through both passes; permuted heads give the nulls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.branching_skip_decoder
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.affine_power_maps import substitution_blind_test as ab1
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.scoring_floors import detection_floor_gradient as ac1
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

N = lp.N
WIDTH = 16
FIRST = 100
KEEP = 0.01
CHUNK = 4096
DEAD = -(10**9)


def decode(c: np.ndarray, *, keys: np.ndarray, kidx: np.ndarray, offs: np.ndarray, sign: int) -> np.ndarray:
    """Return the best path's IoC per (key row, offset), keeping WIDTH paths ranked by the decrypted prefix's IoC."""
    rows, period = len(offs), keys.shape[1]
    j = np.repeat(offs[:, None], WIDTH, axis=1)
    s = np.full((rows, WIDTH), DEAD, np.int64)
    s[:, 0] = 0
    counts = np.zeros((rows, WIDTH, N), np.int16)
    kr = kidx[:, None]
    ar = np.arange(rows)[:, None]
    for i in range(len(c)):
        k0, k1_ = keys[kr, j % period], keys[kr, (j + 1) % period]
        ra, rb = (c[i] - sign * k0) % N, (c[i] - sign * k1_) % N
        sa = s + 2 * np.take_along_axis(counts, ra[..., None], axis=2)[..., 0]
        sb = s + 2 * np.take_along_axis(counts, rb[..., None], axis=2)[..., 0]
        if i:
            sb = np.where((s > DEAD // 2) & (c[i] == (c[i - 1] - sign * k0 + sign * k1_) % N), sb, DEAD)
        else:
            sb = np.full_like(sb, DEAD)
        both = np.concatenate([sa, sb], axis=1)
        top = np.argpartition(-both, WIDTH - 1, axis=1)[:, :WIDTH]
        src, skip = top % WIDTH, top // WIDTH
        r = np.where(skip == 1, np.take_along_axis(rb, src, axis=1), np.take_along_axis(ra, src, axis=1))
        counts = counts[ar, src]
        counts[ar, np.arange(WIDTH)[None, :], r] += 1
        s = np.take_along_axis(both, top, axis=1)
        j = np.take_along_axis(j, src, axis=1) + skip + 1
    n = len(c)
    return s.max(axis=1) / (n * (n - 1)) * N


def two_pass(c: np.ndarray, *, keys: np.ndarray, kidx: np.ndarray, offs: np.ndarray) -> tuple[float, int, int]:
    """Return the best 400-rune IoC over both signs, with its key row and offset, after the 100-rune pass."""
    best = (0.0, -1, -1)
    for sign in (1, -1):
        first = np.concatenate(
            [
                decode(c=c[:FIRST], keys=keys, kidx=kidx[a : a + CHUNK], offs=offs[a : a + CHUNK], sign=sign)
                for a in range(0, len(offs), CHUNK)
            ]
        )
        keep = np.argsort(-first)[: max(1, int(np.ceil(KEEP * len(offs))))]
        full = decode(c=c, keys=keys, kidx=kidx[keep], offs=offs[keep], sign=sign)
        b = int(np.argmax(full))
        if full[b] > best[0]:
            best = (float(full[b]), int(kidx[keep][b]), int(offs[keep][b]))
    return best


def _stream(item: tuple[str, np.ndarray]) -> list[tuple]:
    name, k = item
    n = min(e4.SPAN, len(k) - 2 * ab1.HEAD - 2)
    if n <= 0:
        return []
    keys, offs, kidx = np.asarray(k)[None, :], np.arange(n), np.zeros(n, int)
    rows = []
    for i, c, cn in ab1.HEADS:
        real, _, off = two_pass(c=np.array(c), keys=keys, kidx=kidx, offs=offs)
        rows.append((real, two_pass(c=cn, keys=keys, kidx=kidx, offs=offs)[0], name, i, off))
    return rows


def _cyclic(item: tuple[int, list[tuple[str, list[int]]]]) -> list[tuple]:
    width, group = item
    keys = np.array([k for _, k in group])
    kidx, offs = np.repeat(np.arange(len(keys)), width), np.tile(np.arange(width), len(keys))
    rows = []
    for i, c, cn in ab1.HEADS:
        real, row, off = two_pass(c=np.array(c), keys=keys, kidx=kidx, offs=offs)
        rows.append((real, two_pass(c=cn, keys=keys, kidx=kidx, offs=offs)[0], group[row][0], i, off))
    return rows


def _control(t: int) -> float:
    k = ac1.KEY
    offs = np.arange(min(e4.SPAN, len(k) - 2 * ab1.HEAD - 2))
    return two_pass(c=ac1.CTRL[t], keys=k[None, :], kidx=np.zeros(len(offs), int), offs=offs)[0]


def summary(label: str, rows: list[tuple], floor: float) -> None:
    """Print the real and null maxima and the hits above the control floor for one label."""
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    hits = [r for r in rows if r[0] >= floor and r[0] > null.max()]
    top = max(rows, key=lambda r: r[0])
    print(
        f"AD1 {label}: searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}; hits {len(hits)}; "
        f"real above null in {np.mean(real > null):.3f}; best {top[2][:60]} | segment {top[3]} offset {top[4]}",
        flush=True,
    )
    for r in hits[:10]:
        print(f"   hit {r[0]:.3f} (null {r[1]:.3f}) {r[2][:60]} | segment {r[3]} offset {r[4]}", flush=True)


def main() -> None:
    """Run the controls, then the two-pass decoder search on the heads and permuted nulls."""
    with ProcessPoolExecutor(max_workers=6) as pool:
        ctrl = np.array(list(pool.map(_control, range(ab1.CONTROLS))))
        floor = float(np.percentile(ctrl, 5))
        print(
            f"python {sys.version.split()[0]}; heads {[i for i, _, _ in ab1.HEADS]} of {ab1.HEAD} runes; width {WIDTH}; "
            f"first pass {FIRST} runes keeping {KEEP:.0%}; controls through the full K2 span: IoC "
            f"{ctrl.min():.3f}-{ctrl.max():.3f}, 5th percentile {floor:.3f}",
            flush=True,
        )
        k3 = {**k1.keyword_lists(), **{n: list(k) for n, k in k1.number_lists().items()}}
        groups: dict[int, list[tuple[str, list[int]]]] = {}
        for name, k in k3.items():
            groups.setdefault(len(k), []).append((name, list(k)))
        chunks = [(w, g[s : s + 200]) for w, g in sorted(groups.items()) for s in range(0, len(g), 200)]
        rows = [r for rs in pool.map(_cyclic, chunks) for r in rs]
        summary(label=f"K3 keywords and lines with K5 numbers ({len(k3)} keys)", rows=rows, floor=floor)
        streams = k1.text_streams()
        rows = [r for rs in pool.map(_stream, streams.items()) for r in rs]
        summary(label=f"K2 text streams ({len(streams)}), every offset", rows=rows, floor=floor)


if __name__ == "__main__":
    main()
