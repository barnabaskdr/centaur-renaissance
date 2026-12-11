"""Round #575: the isomorphs #511's deck must leave on Burton-style prose. Equal plaintext runs give ciphertext
stretches with one repeat pattern, the form's only key-search foothold; long windows price it. Stages via STAGE:
calib (simulations only, to fix the window), posthoc, anchors, else real (WIN).
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.long_isomorphs
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.cipher_family_models import moved_deck as r511
from liber_primus.statistics.cipher_family_models import moved_deck_five_texts as r574
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, LEN, SIMS, WINS = lp.N, r511.LEN, 2000, (16, 20, 24, 28, 32, 40)
_TEXT: list[np.ndarray] = []


def _load() -> None:
    _TEXT.append(r574.plaintexts()["Burton"])


def shared(c: np.ndarray, win: int, least: int = 0) -> int:
    """Windows of length win, with at least `least` repeats inside, whose full repeat pattern another window shares."""
    last = np.full(N, -(10**9), dtype=np.int64)
    prev = np.empty(len(c), dtype=np.int64)
    for i, x in enumerate(c.tolist()):
        prev[i] = i - last[x]
        last[x] = i
    idx = np.arange(len(c) - win + 1)[:, None] + np.arange(win)[None, :]
    pat = np.where(prev[idx] <= np.arange(win)[None, :], prev[idx], 0)
    pat = pat[(pat > 0).sum(axis=1) >= least]
    _, cnt = np.unique(pat, axis=0, return_counts=True)
    return int(cnt[cnt >= 2].sum())


def one(seed: int) -> tuple[list[int], list[int]]:
    """One fitted deck on a Burton stretch, and the same stretch under a uniform key, counted at every window."""
    flat, rng = _TEXT[0], np.random.default_rng(seed)
    s0 = int(rng.integers(0, len(flat) - LEN))
    p = flat[s0 : s0 + LEN]
    pick, _ = r574.fit_pairs(p, rng=rng)
    c = r511.deck(p, r511.permutations(pick, rng=rng), rng, "plain")
    u = (p + rng.integers(N, size=LEN)) % N
    if os.environ["STAGE"] == "posthoc":
        return [shared(c, 20, k) for k in (0, 4, 6)], [shared(u, 20, k) for k in (0, 4, 6)]
    return [shared(c, w) for w in WINS], [shared(u, w) for w in WINS]


def run(base: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the deck and floor isomorph counts of SIMS simulations over a pool."""
    with ProcessPoolExecutor(max_workers=12, initializer=_load) as pool:
        rows = list(pool.map(one, range(base, base + SIMS), chunksize=8))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def anchors() -> None:
    """LP2's 20-rune windows sharing a repeat pattern: positions, gaps and repeats inside, described after the run."""
    c, _ = s1.unsolved()
    last = np.full(N, -(10**9), dtype=np.int64)
    prev = np.empty(len(c), dtype=np.int64)
    for i, x in enumerate(c.tolist()):
        prev[i] = i - last[x]
        last[x] = i
    idx = np.arange(len(c) - 20 + 1)[:, None] + np.arange(20)[None, :]
    pat = np.where(prev[idx] <= np.arange(20)[None, :], prev[idx], 0)
    _, inv, cnt = np.unique(pat, axis=0, return_inverse=True, return_counts=True)
    groups: dict[int, list[int]] = {}
    for i, g in enumerate(inv.ravel().tolist()):
        if cnt[g] >= 2:
            groups.setdefault(g, []).append(i)
    for v in sorted(groups.values()):
        print(v, "gaps", np.diff(v).tolist(), "repeats", int((pat[v[0]] > 0).sum()), flush=True)


def main() -> None:
    """Run the stage named by STAGE."""
    stage = os.environ["STAGE"]
    if stage == "calib":
        deck, floor = run(575_000)
        for k, w in enumerate(WINS):
            d, u = deck[:, k], floor[:, k]
            q = np.quantile(d, [0.01, 0.05, 0.5])
            print(
                f"W {w}: deck mean {d.mean():.2f}, share 0 {(d == 0).mean():.4f}, q01/q05/q50 {q}; "
                f"floor mean {u.mean():.3f}, share 0 {(u == 0).mean():.4f}, max {u.max()}",
                flush=True,
            )
        return
    if stage == "posthoc":
        c, _ = s1.unsolved()
        deck, floor = run(575_200_000)
        for k, least in enumerate((0, 4, 6)):
            d = deck[:, k]
            print(
                f"W 20, at least {least} repeats: LP2 {shared(c, 20, least)}; deck mean {d.mean():.2f}, "
                f"share 0 {(d == 0).mean():.4f}; floor mean {floor[:, k].mean():.3f}",
                flush=True,
            )
        return
    if stage == "anchors":
        anchors()
        return
    rules_clean("575")
    w = int(os.environ["WIN"])
    c, _ = s1.unsolved()
    deck, floor = run(575_100_000)
    k = WINS.index(w)
    lp2 = shared(c, w)
    share = float((deck[:, k] <= lp2).mean())
    print(
        f"LP2 {len(c)} runes, W {w}: LP2 {lp2}; deck mean {deck[:, k].mean():.2f}, share <= LP2 {share:.4f}; "
        f"floor mean {floor[:, k].mean():.3f}; excluded {share < 0.01}",
        flush=True,
    )


if __name__ == "__main__":
    main()
