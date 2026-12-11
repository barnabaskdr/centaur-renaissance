"""Round #360: #358's key restarts at doublets with a plant per alignment: the doublet's second rune first under the
new key (at), or the rune after it (after).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.doublet_restart_key
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.doublet_rules.doublet_message_reading import HEADS, stream
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys


def counters(c: list[int], *, delay: int) -> np.ndarray:
    """Return the key counter per rune, restarting at doublets with the given delay."""
    a, out, j = np.array(c), np.zeros(len(c), dtype=np.int64), 0
    for n in range(len(c)):
        if delay == 0 and n and a[n] == a[n - 1]:
            j = 0
        out[n] = j
        j += 1
        if delay == 1 and n and a[n] == a[n - 1]:
            j = 0
    return out


def indicator(c: list[int], *, ks: dict[str, np.ndarray], model: lp.NGram, delay: int) -> tuple[float, str, int]:
    """Return the best score, decrypt and offset of a head under restarts at doublets."""
    best, head = (-99.0, "", -1), np.array(c[:HEADS])
    idx = counters(c=c[:HEADS], delay=delay)
    for name, k in ks.items():
        for sign in (1, -1):
            d = (head[None, :] - sign * k[np.arange(OFFSETS)[:, None] + idx[None, :]]) % lp.N
            sc = model.score_batch(d)
            j = int(np.argmax(sc))
            if sc[j] > best[0]:
                best = (float(sc[j]), f"{name} sign {sign:+d} offset {j} :: {lp.latin(d[j][:30].tolist())}", j)
    return best


def plant(plain: list[int], k: np.ndarray, delay: int) -> list[int]:
    """Encipher a plain text with planted doublets restarting the key at the given alignment."""
    out, n = [], 0
    for i, p in enumerate(plain[:HEADS]):
        if i and i % 150 == 0:
            if delay == 0:
                n = 0
                out.append(out[-1])
                n += 1
            else:
                out.append(out[-1])
                n = 0
            continue
        out.append((p + int(k[1234 + n])) % lp.N)
        n += 1
    return out


def _work(item: tuple[int, list[int], list[int], int]) -> tuple:
    i, c, cn, delay = item
    ks = keys()
    r, n = indicator(c=c, ks=ks, model=d2.MODEL, delay=delay), indicator(c=cn, ks=ks, model=d2.MODEL, delay=delay)
    return r[0], n[0], f"restart, delay {delay}", i, r[1]


def main() -> None:
    """Run the plants for each alignment, then the restart search on the heads and copies."""
    rng = np.random.default_rng(360)
    ks = keys()
    print(f"python {sys.version.split()[0]}; offsets {OFFSETS}; head {HEADS}", flush=True)
    _, _, segs = stream()
    base = [
        (i, seg, dshuffle(np.array(seg), rng=rng))
        for i, seg in zip(lp.UNSOLVED, segs, strict=True)
        if len(seg) >= HEADS
    ]
    for delay, name in ((0, "at"), (1, "after")):
        p = plant(plain=PLAIN[3], k=ks["phi(p_n)"], delay=delay)
        sc, desc, j = indicator(c=p, ks={"phi(p_n)": ks["phi(p_n)"]}, model=HELD, delay=delay)
        print(f"plant {name}: {sc:.3f} at {j}; {desc[:70]}", flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(_work, [(*b, delay) for b in base]))
        k1.report(label=f"#360 restart {name} ({len(rows)} heads)", rows=rows, ctrl=sc)


if __name__ == "__main__":
    main()
