"""Round #358: the 86 doublets as a message (Caesar and Atbash readings of their runes, places and gaps), as repeating
keys (#215's search) and as key-restart indicators under φ(p_n), p_n and the primers.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.doublet_message_reading
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

DRAWS = 2000
HEADS = 400


def stream() -> tuple[list[int], list[int], list[list[int]]]:
    """Return the unsolved runes, their word positions and the segments as rune lists."""
    runes, wordpos = [], []
    segs = []
    for i in lp.UNSOLVED:
        seg = []
        for w in lp.segments()[i][0]:
            runes += w
            wordpos += list(range(len(w)))
            seg += w
        segs.append(seg)
    return runes, wordpos, segs


def sequences() -> dict[str, list[int]]:
    """Return the doublet runes, positions and gaps as sequences to read as messages."""
    r, w, _ = stream()
    at = [n for n in range(1, len(r)) if r[n] == r[n - 1]]
    gaps = [at[0], *np.diff(at).tolist()]
    return {
        "values": [r[n] for n in at],
        "gaps": [g % lp.N for g in gaps],
        "positions": [n % lp.N for n in at],
        "word positions": [w[n] % lp.N for n in at],
        "rune after": [r[min(n + 1, len(r) - 1)] for n in at],
        "rune before": [r[n - 2] for n in at],
    }


def best_reading(x: np.ndarray, *, model: lp.NGram) -> float:
    """Return the best model score of a sequence over all Caesar and Atbash shifts."""
    forms = np.array([(x + s) % lp.N for s in range(lp.N)] + [(28 - x + s) % lp.N for s in range(lp.N)])
    return float(model.score_batch(forms).max())


def restart_decrypt(c: np.ndarray, *, breaks: np.ndarray, k: np.ndarray, sign: int) -> np.ndarray:
    """Decrypt a head under every offset with the key restarting at each break."""
    since = np.arange(len(c)) - breaks
    return (c[None, :] - sign * k[np.arange(OFFSETS)[:, None] + since[None, :]]) % lp.N


def restarts(c: list[int]) -> np.ndarray:
    """Return, per rune, the index of the latest doublet at or before it."""
    a, out, last = np.array(c), np.zeros(len(c), dtype=np.int64), 0
    for n in range(len(c)):
        if n and a[n] == a[n - 1]:
            last = n
        out[n] = last
    return out


def indicator(c: list[int], *, ks: dict[str, np.ndarray], model: lp.NGram) -> tuple[float, str]:
    """Return the best score and decrypt of a head with key restarts at doublets."""
    best, head = (-99.0, ""), np.array(c[:HEADS])
    breaks = restarts(c[:HEADS])
    for name, k in ks.items():
        for sign in (1, -1):
            d = restart_decrypt(c=head, breaks=breaks, k=k, sign=sign)
            sc = model.score_batch(d)
            j = int(np.argmax(sc))
            if sc[j] > best[0]:
                best = (float(sc[j]), f"{name} sign {sign:+d} offset {j} :: {lp.latin(d[j][:30].tolist())}")
    return best


def plant_indicator(plain: list[int], *, k: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Encipher with the key restarting at planted doublets."""
    out, n = [], 0
    for i, p in enumerate(plain[:HEADS]):
        if i and i % 150 == 0:
            n = 0
            out.append(out[-1])
            continue
        out.append((p + int(k[1234 + n])) % lp.N)
        n += 1
    return out


def _work_c(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    ks = keys()
    r, n = indicator(c=c, ks=ks, model=d2.MODEL), indicator(c=cn, ks=ks, model=d2.MODEL)
    return r[0], n[0], "indicator", i, r[1]


def main() -> None:
    """Test the doublet sequences as messages and as restart indicators against random draws."""
    rng = np.random.default_rng(358)
    seq = sequences()
    print(f"python {sys.version.split()[0]}; doublets {len(seq['values'])}", flush=True)
    real = {name: best_reading(np.array(x), model=d2.MODEL) for name, x in seq.items()}
    draws = rng.integers(0, lp.N, (DRAWS, len(seq["values"])))
    null = np.array([best_reading(x, model=d2.MODEL) for x in draws])
    for name, v in real.items():
        print(f"A {name}: best {v:.3f}; p over {DRAWS} draws {(null >= v).mean():.4f}", flush=True)
    top = max(real.values())
    print(f"A best {top:.3f}; null 99.9% {np.quantile(null, 0.999):.3f}; p {(null >= top).mean():.4f}", flush=True)
    ks = dict(seq.items()) | {f"{name} reversed": x[::-1] for name, x in seq.items()}
    ctrl = k1.controls()["K5"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, ks.items()) for r in rs]
        k1.report(label=f"#358 B repeating keys, skip rule ({len(ks)})", rows=rows, ctrl=ctrl)
        rows = [r for rs in pool.map(t21._work_f, ks.items()) for r in rs]
        k1.report(label=f"#358 B repeating keys, F rule ({len(ks)})", rows=rows, ctrl=ctrl)
    phi = keys()["phi(p_n)"]
    plant = plant_indicator(plain=PLAIN[3], k=phi, rng=rng)
    ctc = indicator(c=plant, ks={"phi(p_n)": phi}, model=HELD)
    print(f"C control {ctc[0]:.3f} {ctc[1][:70]}", flush=True)
    _, _, segs = stream()
    items = []
    for i, seg in zip(lp.UNSOLVED, segs, strict=True):
        if len(seg) >= HEADS:
            items.append((i, seg, dshuffle(np.array(seg), rng=rng)))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work_c, items))
    k1.report(label=f"#358 C restart at doublets ({len(rows)} segments)", rows=rows, ctrl=ctc[0])


if __name__ == "__main__":
    main()
