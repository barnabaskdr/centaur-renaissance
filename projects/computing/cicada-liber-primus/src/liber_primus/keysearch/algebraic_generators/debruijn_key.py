"""Round #544: a de Bruijn key, B(29, 3) or B(29, 4) by the Lyndon-word algorithm, read cyclically from any offset
under the skip rule; #004.2's beam, model, null and hit line on 200-rune heads. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.debruijn_key
"""

import os
from concurrent.futures import ProcessPoolExecutor

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, CHUNK = lp.N, 2000
SPAN = 2 * d2.HEAD + 8


def debruijn(n: int) -> list[int]:
    """Wikipedia's Lyndon-word construction over alphabet size N."""
    a, seq = [0] * N * n, []

    def db(t: int, *, p: int) -> None:
        if t > n:
            if n % p == 0:
                seq.extend(a[1 : p + 1])
        else:
            a[t] = a[t - p]
            db(t + 1, p=p)
            for j in range(a[t - p] + 1, N):
                a[t] = j
                db(t + 1, p=t)

    db(1, p=1)
    return seq


SEQS = {n: debruijn(n) for n in (3, 4)}


def window(seq: list[int], off: int) -> list[int]:
    """Return the cyclic window of the sequence at an offset."""
    return [seq[(off + i) % len(seq)] for i in range(SPAN)]


def work(job: tuple) -> tuple:
    """Search one chunk of offsets of a de Bruijn sequence and return its best scores."""
    n, start = job
    seq, best = SEQS[n], (-99.0, -99.0, "")
    for off in range(start, min(start + CHUNK, len(seq))):
        k = window(seq, off)
        for sign in (1, -1):
            for i, c, cn in d2.CIPHERS:
                sc, p = decrypt(c, k=k, off=0, sign=sign, model=d2.MODEL)
                scn, _ = decrypt(cn, k=k, off=0, sign=sign, model=d2.MODEL)
                if sc > best[0]:
                    best = (sc, best[1], f"B(29,{n}) offset {off} sign {sign:+d} seg {i} :: {lp.latin(list(p[:30]))}")
                best = (best[0], max(best[1], scn), best[2])
    return best


def control() -> None:
    """Plant a de Bruijn-enciphered head and check the search recovers it."""
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for n, off in ((3, 12345), (4, 500000)):
        k = window(SEQS[n], off)
        out, j = [], 0
        for pr in d2.plain[3][: d2.HEAD]:
            c = (pr + k[j]) % N
            j += 1
            if out and c == out[-1] and avoid.RNG.random() < 0.81:
                c = (pr + k[j]) % N
                j += 1
            out.append(c)
        sc, _ = decrypt(out, k=k, off=0, sign=1, model=held)
        print(f"control B(29,{n}) at {off}: {sc:.3f}; hit {sc >= d2.HIT}", flush=True)


def main() -> None:
    """Print the sequence lengths, run the control and, at the real stage, the search."""
    print({n: len(s) for n, s in SEQS.items()}, flush=True)
    control()
    if os.environ["STAGE"] != "real":
        return
    rules_clean("544")
    jobs = [(n, s) for n, seq in SEQS.items() for s in range(0, len(seq), CHUNK)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(work, jobs))
    real, null = max(r[0] for r in rows), max(r[1] for r in rows)
    print(
        f"offsets {sum(len(s) for s in SEQS.values())}; real max {real:.3f}, null max {null:.3f}, hit {real >= d2.HIT}"
    )
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} {r[2]}", flush=True)


if __name__ == "__main__":
    main()
