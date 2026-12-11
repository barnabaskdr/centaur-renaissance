"""Round #422: the key dealt centre-out or outside-in within each word, line or page, the skip checked against output
neighbours already written, φ(p_n), p_n and the primers; a 30-rune prefilter then a leaf beam per unit.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.centre_out_dealing
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM, dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS, units

TOP = 32
ORDERS = ("centre left", "centre right", "outside first", "outside last")
UNITS = ("word", "line", "page")
LEAVES, CHUNK = 32, 20
FORMS = list(itertools.product(UNITS, ORDERS))


def peel(n: int, *, order: str) -> list[int]:
    """Indices of a unit of n runes in dealing order; the two tie-breaks name which side goes first."""
    side = order.split()[1]
    ix = list(range(n))
    if order.startswith("outside"):
        low, high = ix[: (n + 1) // 2], ix[(n + 1) // 2 :][::-1]
        pair = (low, high) if side == "first" else (high, low)
        return [x for ab in itertools.zip_longest(*pair) for x in ab if x is not None]
    mid = (n - 1) // 2
    left, right = ix[: mid + 1][::-1], ix[mid + 1 :]
    pair = (left, right) if side == "left" else (right, left)
    return [x for ab in itertools.zip_longest(*pair) for x in ab if x is not None]


def deal(numbers: list[int], *, order: str) -> list[list[int]]:
    """Positions per unit in dealing order, cut at the head's rune count."""
    out, left, i = [], d2.HEAD, 0
    while i < len(numbers) and left:
        j = i
        while j < len(numbers) and numbers[j] == numbers[i]:
            j += 1
        unit = [i + x for x in peel(j - i, order=order)][:left]
        out.append(unit)
        left -= len(unit)
        i = j
    return out


def written(units_: list[list[int]]) -> dict[int, list[int]]:
    """Each dealt position's output neighbours already written when it is reached."""
    rank = {q: n for n, q in enumerate(x for u in units_ for x in u)}
    return {q: [m for m in (q - 1, q + 1) if rank.get(m, 1 << 30) < rank[q]] for q in rank}


def encipher(plain: list[int], *, units_: list[list[int]], k: np.ndarray, off: int) -> np.ndarray:
    """Return the plaintext enciphered with the key dealt unit by unit, skipping on written neighbours."""
    near, j = written(units_), off
    c = np.full(len(plain), -1, dtype=np.int64)
    for q in (x for u in units_ for x in u):
        v = (plain[q] + int(k[j % len(k)])) % lp.N
        j += 1
        if any(c[m] == v for m in near[q]) and avoid.RNG.random() < 0.81:
            v = (plain[q] + int(k[j % len(k)])) % lp.N
            j += 1
        c[q] = v
    return c


def decrypt(
    c: np.ndarray, *, units_: list[list[int]], k: np.ndarray, sign: int, model: lp.NGram
) -> tuple[float, tuple[int, ...]]:
    """Return the best score and plaintext of a leaf beam over each unit's dealt key."""
    near, beams = written(units_), [(0.0, 0, ())]
    n = len(k)
    for unit in units_:
        back = np.argsort(unit)
        nxt = []
        for sc, j0, p in beams:
            leaves = [(j0, ())]
            for t, q in enumerate(unit, 1):
                grown = []
                for j, v in leaves:
                    ki, kn = int(k[j % n]), int(k[(j + 1) % n])
                    grown.append((j + 1, (*v, (int(c[q]) - sign * ki) % lp.N)))
                    alt = (int(c[q]) - sign * kn) % lp.N
                    if any(int(c[m]) != int(c[q]) and (alt + sign * ki) % lp.N == int(c[m]) for m in near[q]):
                        grown.append((j + 2, (*v, alt)))
                leaves = grown
                if t % CHUNK == 0 and len(leaves) > LEAVES:
                    part = model.score_batch(np.array([v for _, v in leaves])[:, np.argsort(unit[:t])])
                    leaves = [leaves[m] for m in np.argsort(-part)[:LEAVES]]
            xs = np.array([v for _, v in leaves])[:, back]
            pre = np.tile(np.array(p[-2:], dtype=np.int64), (len(xs), 1))
            full = np.hstack([pre, xs])
            inc = model.lt[full[:, :-2], full[:, 1:-1], full[:, 2:]].sum(1) if full.shape[1] >= 3 else np.zeros(len(xs))
            if len(p) < 2:
                inc = inc + model.lu[full[:, : 2 - len(p)]].sum(1)
            nxt += [(sc + float(inc[m]), leaves[m][0], (*p, *xs[m].tolist())) for m in range(len(xs))]
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    sc, _, p = beams[0]
    return sc / d2.HEAD, p


def search(c: np.ndarray, units_: list[list[int]], ks: dict, model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Prefilter offsets and signs for each key, then decrypt the top candidates."""
    first = np.array([x for u in units_ for x in u][:PRE])
    back, out = np.argsort(first), {}
    for name, k in ks.items():
        win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE - 1], PRE)
        for sign in (1, -1):
            xs = (c[first][None, :] - sign * win) % lp.N
            pre = model.score_batch(xs[:, back])
            best = (-99.0, "")
            for j in np.argsort(-pre)[:TOP]:
                sc, p = decrypt(c, units_=units_, k=k[int(j) :], sign=sign, model=model)
                if sc > best[0]:
                    best = (sc, f"offset {int(j)} :: {lp.latin(p[:30])}")
            out[f"{name}, sign {sign:+d}"] = best
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, numbers, unit, order, ks = item
    dealt = deal(numbers[unit], order=order)
    real, null = search(c, dealt, ks, d2.MODEL), search(cn, dealt, ks, d2.MODEL)
    return [(real[k][0], null[k][0], f"{unit} {order} {k}", i, real[k][1]) for k in real]


def main() -> None:
    """Check each head, then search every dealing form with controls and permuted copies."""
    ks = keys()
    rng = np.random.default_rng(422)
    heads = []
    for i, c, _ in d2.CIPHERS:
        runes, numbers = units(TEXTS[i])
        if not runes[: d2.HEAD] == list(c):
            raise ValueError("failed check: runes[:d2.HEAD] == list(c)")
        heads.append((i, np.array(runes), np.array(dshuffle(np.array(runes), rng=rng)), numbers))
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; forms {len(FORMS)}; plain {len(PLAIN[3])}", flush=True)
    best, plain = -99.0, PLAIN[3] * 3
    numbers = heads[0][3]
    for unit, order in (FORMS[0], FORMS[2], FORMS[5], FORMS[7], FORMS[8], FORMS[11]):
        name, runs = "phi(p_n)", []
        dealt = deal(numbers[unit], order=order)
        span = max(x for u in dealt for x in u) + 2
        print(f"{unit} {order}: units {len(dealt)}, span {span}, first {dealt[0][:6]}", flush=True)
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]))), int(rng.integers(0, 4000))
            c = encipher(plain[s : s + span], units_=dealt, k=ks[name], off=off)
            runs.append(search(c, dealt, {name: ks[name]}, HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {unit} {order}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    items = [(i, c, cn, nums, u, o, ks) for i, c, cn, nums in heads for u, o in FORMS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#422 key dealt by peeling ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
