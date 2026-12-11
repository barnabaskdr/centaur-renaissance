"""Roadmap #020.1's re-scoring pass and #020.2: #018.2's real searches and their difference-permuted nulls, each best
head decryption extended over its whole segment and scored there, then the five best head candidates of real and
null runs hill-climbed one key position at a time.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.rescored_real_searches
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.cribs_and_gates import prime_sentence_gate as w2
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle
from liber_primus.statistics.prime_numerology import prime_validator_power as u1

CLIMB_CHANGES = 40
TOP = 5
F1_MEAN = -4.016  # Round #019's mean head score with the whole key right
DESC = re.compile(r"sign ([+-]\d) offset (\d+)")
_rng = np.random.default_rng(3301)
NULL = {i: dshuffle(np.array(c), rng=_rng) for i, c in w2.FULL.items()}


def _search(family: str, k: list[int], c: list[int]) -> tuple[float, int, int] | None:
    sc, desc = (
        e4.search(c=c, k=np.array(k), model=d2.MODEL) if family == "K2" else k1.cyclic_search(c, k=k, model=d2.MODEL)
    )
    m = DESC.search(desc)
    return (sc, int(m.group(1)), int(m.group(2))) if m else None


def _work(item: tuple[str, str, list[int]]) -> list[tuple]:
    family, name, k = item
    rows = []
    for i in w2.FULL:
        for kind, full in (("real", w2.FULL[i]), ("null", NULL[i])):
            if hit := _search(family=family, k=k, c=full[: k1.HEAD]):
                sc, sign, off = hit
                whole, _ = decrypt(full, k=k, off=off, sign=sign, model=d2.MODEL)
                rows.append((kind, family, name, i, sc, whole, sign, off))
    return rows


def climb(c: list[int], *, p: list[int] | np.ndarray) -> float:
    """Greedily change one plaintext rune at a time (one key position), at most CLIMB_CHANGES times."""
    p = np.asarray(p)
    cur = d2.MODEL.score(p)
    for _ in range(CLIMB_CHANGES):
        cand = np.repeat(p[None, :], len(p) * lp.N, axis=0)
        pos = np.repeat(np.arange(len(p)), lp.N)
        cand[np.arange(len(cand)), pos] = np.tile(np.arange(lp.N), len(p))
        scores = d2.MODEL.score_batch(cand)
        j = int(np.argmax(scores))
        if scores[j] <= cur:
            break
        cur, p = float(scores[j]), cand[j]
    return cur


def main() -> None:
    """Rescore each family's best head decryptions over whole segments and hill-climb the top ones."""
    print(f"python {sys.version.split()[0]}; climb up to {CLIMB_CHANGES} of {k1.HEAD} positions; top {TOP}")
    items = [("K5", n, k) for n, k in k1.number_lists().items()]
    items += [("U3a", n, k) for n, k in u1.line_keys(t21.square()).items()]
    items += [("T21", n, k) for n, k in t21.keys(t21.square()).items()]
    items += [("K2", n, list(k)) for n, k in k1.text_streams().items()]
    keys = {(f, n): k for f, n, k in items}
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, items, chunksize=4) for r in rs]
    print("Y1 re-scoring over whole segments: family maxima, real against null")
    for fam in ("K5", "U3a", "T21", "K2"):
        real = [r for r in rows if r[1] == fam and r[0] == "real"]
        null = [r for r in rows if r[1] == fam and r[0] == "null"]
        rh, nh = max(r[4] for r in real), max(r[4] for r in null)
        rw, nw = max(r[5] for r in real), max(r[5] for r in null)
        best = max(real, key=lambda r: r[5])
        print(
            f"   {fam} ({len(real)} searches): head {rh:.3f} against {nh:.3f}; whole segment {rw:.3f} against "
            f"{nw:.3f}; real above null {rw > nw}; best {best[2]} | segment {best[3]}"
        )
    print(f"Y2 hill-climbs from the top {TOP} head candidates (a real climb counts above every null and {F1_MEAN})")
    finals = {}
    for kind in ("real", "null"):
        top = sorted((r for r in rows if r[0] == kind), key=lambda r: -r[4])[:TOP]
        finals[kind] = []
        for r in top:
            _, fam, name, i, sc, _, sign, off = r
            c = (w2.FULL[i] if kind == "real" else NULL[i])[: k1.HEAD]
            _, p = decrypt(c, k=keys[(fam, name)], off=off, sign=sign, model=d2.MODEL)
            end = climb(c=c, p=list(p))
            finals[kind].append(end)
            print(f"   {kind} {fam} {name} | segment {i}: {sc:.3f} → {end:.3f}")
    best = max(finals["real"])
    print(
        f"   real best {best:.3f}, null best {max(finals['null']):.3f}; counts "
        f"{best > max(finals['null']) and best > F1_MEAN}"
    )


if __name__ == "__main__":
    main()
