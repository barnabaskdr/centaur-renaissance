"""Round #483: a running composition in the affine group, g_i = h_i ∘ g_(i−1) or g_(i−1) ∘ h_i with h_i = a_i x + b_i
from two named streams, b later by 0 to 8, c_i = g_i(p_i). Prefix products give every entry's g from one pass, so
all entries to 4,999 cost one table. Six prefilter windows, then #413's skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.affine_group_composition
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.affine_power_maps.per_rune_affine import INV, STREAMS, decrypt, encipher, forward
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE

M, LAGS, KEY, TOP = lp.N, 17, 240, 64
ORDERS = ("h after g", "g after h")


def prefix(an: str, bn: str, lag: int, order: str) -> tuple[np.ndarray, np.ndarray]:
    """A_j and B_j of g after j steps, index 0 the identity."""
    a, b = forward(STREAMS[an])[:-LAGS], STREAMS[bn][lag:]
    big, small = np.empty(len(a) + 1, dtype=np.int64), np.empty(len(a) + 1, dtype=np.int64)
    big[0], small[0] = 1, 0
    for j in range(len(a)):
        big[j + 1] = big[j] * a[j] % M
        step = a[j] * small[j] + b[j] if order == ORDERS[0] else small[j] + big[j] * b[j]
        small[j + 1] = step % M
    return big, small


def entered(big: np.ndarray, *, small: np.ndarray, s: np.ndarray, idx: np.ndarray, order: str) -> tuple:
    """g from entry s read at key steps idx: the prefix g with the first s steps cancelled."""
    inv = INV[big[s]]
    shape = (-1,) + (1,) * (idx.ndim - 1)
    a = big[idx + 1] * inv.reshape(shape) % M
    if order == ORDERS[0]:
        return a, (small[idx + 1] - a * small[s].reshape(shape)) % M
    return a, (small[idx + 1] - small[s].reshape(shape)) * inv.reshape(shape) % M


def search(c: list[int], model: lp.NGram, forms: list[tuple]) -> dict[tuple, tuple[float, str]]:
    """Search every composition form over the offsets with the prefilter windows and the skip beam."""
    arr, ss, out = np.array(c), np.arange(OFFSETS), {}
    for form in forms:
        an, bn, lag, order = form
        big, small = prefix(an, bn, lag, order)
        starts = set()
        for w in range(0, 76, 15):
            for back in range(w // 15 + 1):
                idx = ss[:, None] + w - back + np.arange(PRE)
                a, b = entered(big, small=small, s=ss, idx=idx, order=order)
                pre = model.score_batch(((arr[w : w + PRE][None, :] - b) * INV[a]) % M)
                starts |= {int(j) for j in np.argsort(-pre)[:TOP]}
        best = (-99.0, "")
        for s in starts:
            one = np.array([s])
            a, b = entered(big, small=small, s=one, idx=one[:, None] + np.arange(KEY), order=order)
            sc, p = decrypt(c, a=a[0], b=b[0], model=model)
            if sc > best[0]:
                best = (float(sc), f"entry {s} :: {lp.latin(list(p[:30]))}")
        out[form] = best
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, forms = item
    real, null = search(c, d2.MODEL, forms), search(cn, d2.MODEL, forms)
    return [(real[k][0], null[k][0], " ".join(map(str, k)), i, real[k][1]) for k in real]


def _control(item: tuple) -> float:
    c, form = item
    return search(c, HELD, [form])[form][0]


def main() -> None:
    """Run the planted controls and the composition search on the unsolved heads and their nulls."""
    rng = np.random.default_rng(483)
    named = ("p_n", "phi(p_n)", "n")
    forms = [(a, b, g, o) for a in named for b in named for g in range(9) for o in ORDERS]
    forms += [(u, v, 0, o) for w in k1.PRIMERS for q in named[:2] for u, v in ((w, q), (q, w)) for o in ORDERS]
    print(f"forms {len(forms)}; searches {8 * len(forms)}", flush=True)
    jobs = []
    for a, b in (("p_n", "phi(p_n)"), ("phi(p_n)", "p_n"), ("n", "phi(p_n)"), ("DIVINITY", "p_n")):
        for j in range(10):
            s, t, g, o = (
                int(rng.integers(0, 4000)),
                int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)),
                j % LAGS,
                ORDERS[j % 2],
            )
            big, small = prefix(a, b, g, o)
            one = np.array([s])
            x, y = entered(big, small=small, s=one, idx=one[:, None] + np.arange(KEY), order=o)
            jobs.append((encipher(PLAIN[3][t : t + d2.HEAD], a=x[0], b=y[0], off=0, rng=rng), (a, b, g, o)))
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(_control, jobs))
        for n in range(4):
            part = runs[10 * n : 10 * n + 10]
            print(
                f"controls form {n}: {sum(r >= k1.HIT for r in part)} of 10, {sorted(round(r, 3) for r in part)}",
                flush=True,
            )
        if os.environ.get("CONTROLS_ONLY"):
            return
        n = len(forms) // 20 + 1
        chunks = [forms[j : j + n] for j in range(0, len(forms), n)]
        rows = [r for p in pool.map(_work, [(i, c, cn, ch) for i, c, cn in d2.CIPHERS for ch in chunks]) for r in p]
    k1.report(label=f"#483 running affine composition ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
