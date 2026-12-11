"""Round #362: #359's period-aware skip decoder over the named streams not yet run; a stream counts only if its offsets
give distinct decrypts.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.period_decoder_more_streams
"""

import os
import sys
import time

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.period_aware_skip_decoder import (
    HEAD,
    LOGD,
    LOGS,
    OFFSETS,
    PERIODS,
    WIDTH,
    heads,
    scan,
)

MIN_DISTINCT = 1000
DONE = ("primes", "phi(primes)")  # #359 ran them, and one constant apart they score alike


def stat(c: list[int], k: np.ndarray) -> tuple[float, int, int]:
    """Return the highest z-score over offsets and periods, with its offset and period."""
    v = scan(np.array(c[:HEAD], dtype=np.int64), np.asarray(k, dtype=np.int64), PERIODS, OFFSETS, WIDTH, LOGS, LOGD)
    z = (v - v.mean(axis=0)) / v.std(axis=0)
    t, n = np.unravel_index(int(np.argmax(z)), z.shape)
    return float(z[t, n]), int(t), int(PERIODS[n])


def plant(word: list[int], k: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Return segment 4's head under an inner keyword and a key stream, with random skips."""
    out, j = [], 1234
    for i, x in enumerate(PLAIN[3][:HEAD]):
        y = (x + word[i % len(word)] + int(k[j])) % lp.N
        j += 1
        if out and y == out[-1] and rng.random() < 0.81:
            y = (x + word[i % len(word)] + int(k[j])) % lp.N
            j += 1
        out.append(int(y))
    return out


def distinct(k: np.ndarray) -> int:
    """Return the number of distinct 40-rune windows among the key's offsets."""
    win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + 39], 40)
    return len({w.tobytes() for w in win})


def main() -> None:
    """Select the usable streams, gate on the plants, then score every head against permuted copies."""
    rng = np.random.default_rng(362)
    ks = {n: np.asarray(k, dtype=np.int64) for n, k in r95.streams().items()}
    use = {}
    for n, k in ks.items():
        d = distinct(k) if len(k) >= OFFSETS + 2 * HEAD + 2 else 0
        print(f"stream {n}: length {len(k)}, distinct windows {d}", flush=True)
        if d >= MIN_DISTINCT and n not in DONE:
            use[n] = k
    print(f"python {sys.version.split()[0]}; streams {list(use)}", flush=True)
    zs, ok = [], True
    for name, k in use.items():
        for word in ("DIVINITY", "FIRFUMFERENFE"):
            t = time.time()
            pv, pt, pp = stat(c=plant(word=runes(word), k=k, rng=rng), k=k)
            zs.append(pv)
            ok = ok and abs(pt - 1234) <= 2
            print(f"plant {name} {word}: z {pv:.2f} at {pt} period {pp}; {time.time() - t:.0f} s", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    rows = []
    for i, seg in heads():
        cn = dshuffle(np.array(seg), rng=rng)
        for name, k in use.items():
            rv, rt, rp = stat(c=seg, k=k)
            nv, _, _ = stat(c=cn, k=k)
            rows.append((rv, nv, name, i, f"index {rt} period {rp}"))
            print(f"   segment {i} {name}: real {rv:.2f}, null {nv:.2f}", flush=True)
    nmax = max(r[1] for r in rows)
    line = (nmax + min(zs)) / 2
    hits = [r for r in rows if r[0] > nmax and r[0] >= line]
    top = max(r[0] for r in rows)
    print(
        f"#362 gate {ok}; null pool max {nmax:.2f}; line {line:.2f}; real max {top:.2f}; hits {len(hits)}", flush=True
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.2f} (null {r[1]:.2f}) {r[2]} segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
