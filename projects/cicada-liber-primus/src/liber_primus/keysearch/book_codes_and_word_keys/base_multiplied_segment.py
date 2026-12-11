"""Round #570: each unsolved segment as a base-29 number multiplied by a book constant, C = P K mod 29^n. The low 60
digits of P depend only on C's and K's, so P's are C times K's inverse mod 29^60 (or times K), least significant
digit at the segment's end or start; nulls are difference-permuted blocks. Stages: control, real, addendum.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.base_multiplied_segment
"""

import os

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, LOW = lp.N, 60
M = N**LOW


def number(lsd_first: list[int]) -> int:
    """Return the integer whose base-29 digits are given least significant first."""
    return sum(d * N**i for i, d in enumerate(lsd_first))


def digits(x: int) -> list[int]:
    """Return the low LOW base-29 digits of an integer, least significant first."""
    out = []
    for _ in range(LOW):
        x, d = divmod(x, N)
        out.append(d)
    return out


def constants() -> dict[str, int]:
    """Return the book constants reduced mod 29^LOW, dropping multiples of 29."""
    h = int.from_bytes(k1.DWH, "big"), int.from_bytes(k1.DWH, "little")
    out = {f"seed {s}": s for s in e2.seeds()} | {"hash big-endian": h[0], "hash little-endian": h[1]}
    return {n: k % M for n, k in out.items() if k % N}


def decode(block: list[int], *, lsd: str, k: int) -> list[int]:
    """The block in reading order; the product's low digits sit at its end ("end") or start ("start")."""
    x = number(block[::-1] if lsd == "end" else block)
    p = digits(x * k % M)
    return p[::-1] if lsd == "end" else p


def best(
    block: list[int], lsd: str, ks: dict[str, tuple[int, int]], model: lp.NGram, varied: bool = False
) -> tuple[float, str]:
    """Best decode; varied keeps only outputs using at least 12 distinct runes (the addendum's after-the-run filter)."""
    names, rows = [], []
    for name, (k, inv) in ks.items():
        for way, m in (("times K inverse", inv), ("times K", k)):
            row = decode(block=block, lsd=lsd, k=m)
            if not varied or len(set(row)) >= 12:
                names.append(f"{name} {way}")
                rows.append(row)
    sc = model.score_batch(np.array(rows))
    j = int(np.argmax(sc))
    return float(sc[j]), f"{names[j]} :: {lp.latin(rows[j][:30])}"


def blocks() -> list[tuple[int, str, list[int]]]:
    """Return the first and last LOW runes of every unsolved segment."""
    out = []
    for i in lp.UNSOLVED:
        s = [r for w in lp.segments()[i][0] for r in w]
        out += [(i, "end", s[-LOW:]), (i, "start", s[:LOW])]
    return out


def main() -> None:
    """Run the control and, at the real stages, the multiplied-segment test on the blocks and nulls."""
    stage = os.environ["STAGE"]
    ks = {n: (k, pow(k, -1, M)) for n, k in constants().items()}
    print(f"constants {len(ks)} (multiples of 29 dropped); digits {LOW}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    p = list(d2.plain[3][:LOW])
    for name, lsd in (("seed 3301", "end"), ("hash big-endian", "start")):
        c = decode(block=p, lsd=lsd, k=ks[name][0])
        sc, desc = best(block=c, lsd=lsd, ks=ks, model=held)
        plain_sc = float(held.score_batch(np.array([p]))[0])
        print(f"control {name}, low digit at {lsd}: {sc:.3f} ({desc[:40]}); plaintext {plain_sc:.3f}", flush=True)
    if stage not in ("real", "addendum"):
        return
    rules_clean("570")
    rng = np.random.default_rng(570)
    varied = stage == "addendum"
    if varied:
        print(f"addendum: control plaintext distinct runes {len(set(p))}", flush=True)
    rows = []
    for i, lsd, b in blocks():
        real, desc = best(block=b, lsd=lsd, ks=ks, model=d2.MODEL, varied=varied)
        null, _ = best(block=dshuffle(np.array(b), rng=rng), lsd=lsd, ks=ks, model=d2.MODEL, varied=varied)
        rows.append((real, null, i, lsd, desc))
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"blocks {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}")
    print(f"hits {((real >= d2.HIT) & (real > null.max())).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[2]} low digit at {r[3]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
