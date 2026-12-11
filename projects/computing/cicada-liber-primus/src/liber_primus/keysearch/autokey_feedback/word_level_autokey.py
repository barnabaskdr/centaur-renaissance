"""Round #558: a word-level plaintext autokey under page 56's streams: c = p + s*k_j + t*W, W the prior plaintext word
cycled over the current word (none for the first), k phi(p_n) or p_n mod 29 under the skip rule. A width-4 skip beam
over every offset below 5,000, signs s and t, on the eight 200-rune heads. Stages: control, real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.word_level_autokey
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, HEAD, OFFSETS, BEAM = lp.N, 200, 5000, 4
_P = lp.primes(OFFSETS + 3 * HEAD)
STREAMS = {"phi(p)": [(p - 1) % N for p in _P], "p": [p % N for p in _P]}


def head_words(words: list[list[int]]) -> list[list[int]]:
    """Return the words of a segment cut to the first HEAD runes."""
    out, n = [], 0
    for w in words:
        if n >= HEAD:
            break
        out.append(w[: HEAD - n])
        n += len(out[-1])
    return out


def starts(words: list[list[int]]) -> list[tuple[int, int, int]]:
    """Per rune: (start of its word, start of the previous word, position in its word)."""
    out, s, prev = [], 0, -1
    for w in words:
        out += [(s, prev, q) for q in range(len(w))]
        prev, s = s, s + len(w)
    return out


def encipher(words: list[list[int]], *, k: list[int], off: int, t: int) -> list[int]:
    """Encipher with the previous plaintext word cycled over each word added to the key."""
    out, j, prev = [], off, []
    for w in words:
        for q, p in enumerate(w):
            a = t * prev[q % len(prev)] if prev else 0
            c = (p + k[j] + a) % N
            j += 1
            if out and c == out[-1] and avoid.RNG.random() < 0.81:
                c = (p + k[j] + a) % N
                j += 1
            out.append(c)
        prev = w
    return out


def decode(c: list[int], *, pos: list[tuple[int, int, int]], k: list[int], off: int, s: int, t: int, model) -> tuple:
    """Decode a ciphertext by skip beam under the stream and previous-word feedback."""
    beams = [(0.0, off, ())]
    for i, ci in enumerate(c):
        ws, pv, q = pos[i]
        nxt = []
        for sc, j, p in beams:
            prev = p[pv:ws] if pv >= 0 else ()
            a = t * prev[q % len(prev)] if prev else 0
            opts = [((ci - s * k[j] - a) % N, j + 1)]
            if i and ci != c[i - 1]:
                r = (ci - s * k[j + 1] - a) % N
                if (r + s * k[j] + a) % N == c[i - 1]:
                    opts.append((r, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], pos: list, model) -> tuple[float, str]:
    """Search every stream, sign pair and offset for the best decode."""
    best = (-99.0, "")
    for name, k in STREAMS.items():
        for s in (1, -1):
            for t in (1, -1):
                for off in range(OFFSETS):
                    sc, p = decode(c, pos=pos, k=k, off=off, s=s, t=t, model=model)
                    if sc > best[0]:
                        best = (sc, f"{name} s {s:+d} t {t:+d} offset {off} :: {lp.latin(p[:30])}")
    return best


def heads() -> list[tuple[int, list[int], list[int], list]]:
    """Return the eight heads, their permuted copies and word positions."""
    rng = np.random.default_rng(558)
    out = []
    for i in lp.UNSOLVED:
        ws = head_words(lp.segments()[i][0])
        c = [r for w in ws for r in w]
        if len(c) < HEAD:
            continue
        d = rng.permutation(np.diff(c) % N)
        cn = [int(x) for x in (c[0] + np.r_[0, np.cumsum(d)]) % N]
        out.append((i, c, cn, starts(ws)))
    return out


def work(job: tuple) -> tuple:
    """Search one head and its copy and return the real and null scores."""
    i, c, cn, pos = job
    real, null = search(c, pos, d2.MODEL), search(cn, pos, d2.MODEL)
    return real[0], null[0], i, real[1]


def main() -> None:
    """Run the control and, at the real stage, the word-level autokey search."""
    stage = os.environ["STAGE"]
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    pw = head_words(lp.plain_segments()[3])
    pos = starts(pw)
    t0 = time.time()
    for off, t, name in ((1234, 1, "phi(p)"), (77, -1, "p")):
        c = encipher(pw, k=STREAMS[name], off=off, t=t)
        sc, desc = search(c, pos, held)
        print(f"control {name} t {t:+d} at offset {off}: {sc:.3f} ({desc[:44]}); hit {sc >= d2.HIT}", flush=True)
    t1 = time.time()
    for off in range(200):
        decode(c, pos=pos, k=STREAMS["p"], off=off, s=1, t=1, model=held)
    per = (time.time() - t1) / 200
    print(f"decode {per * 1000:.1f} ms; projected {per * OFFSETS * 8 * 16 / 8 / 60:.1f} min on 8 workers", flush=True)
    if stage != "real":
        return
    rules_clean("558")
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(work, heads()))
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"heads {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0]):
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[2]} {r[3]}", flush=True)
    print(f"seconds {time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
