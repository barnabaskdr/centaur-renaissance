"""Round #574: #511's plaintext-moved deck over five plaintexts, not one novel: Pride and Prejudice as written and with
THE, AND, OF and HE fused, Burton, GEB and Liber Aleph. Per plaintext, 2,000 decks fitted to LP2's doublets; the
share whose isomorph count T10 sits at or below LP2's 474 prices the exclusion. Stages: time, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.moved_deck_five_texts
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.statistics.cipher_family_models import moved_deck as r511
from liber_primus.statistics.depth_and_cribs import fused_depth_test as f
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, LEN, SIMS = lp.N, r511.LEN, 2000


def _text(path, cut: bool) -> np.ndarray:
    t = path.read_text(encoding="utf-8", errors="ignore")
    t = t[t.index("*** START") : t.index("*** END")] if cut else t
    return np.array([r for w in e6.words(t) for r in w], dtype=np.int64)


def plaintexts() -> dict[str, np.ndarray]:
    """Return the five plaintext rune arrays by name, including the fused Pride and Prejudice."""
    keys = lp.RAW / "keytexts"
    return {
        "Pride and Prejudice": np.array([r for w in e6.english() for r in w], dtype=np.int64),
        "Pride and Prejudice, fused": f.fused_flat(),
        "Burton": _text(lp.RAW / "corpora" / "early" / "pg10800.txt", True),
        "GEB": _text(keys / "geb.txt", False),
        "Liber Aleph": _text(keys / "liber_aleph.txt", False),
    }


_TEXTS: dict[str, np.ndarray] = {}


def _load() -> None:
    _TEXTS.update(plaintexts())


def fit_pairs(p: np.ndarray, *, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """#511's greedy fit, restarted from a fresh pick after 20,000 idle steps, since it can stall outside 76 to 96."""
    pairs = np.bincount(p[:-1] * N + p[1:], minlength=N * N).reshape(N, N)
    for restart in range(1000):
        pick = rng.integers(0, N, size=N)
        total, idle = int(pairs[np.arange(N), pick].sum()), 0
        while not 76 <= total <= 96 and idle < 20_000:
            a, b = int(rng.integers(N)), int(rng.integers(N))
            new = total - pairs[a, pick[a]] + pairs[a, b]
            idle += 1
            if abs(new - 86) < abs(total - 86):
                pick[a], total, idle = b, int(new), 0
        if 76 <= total <= 96:
            return pick, restart
    raise ValueError("no fit in 1,000 restarts")


def one(job: tuple[str, int]) -> tuple[int, int, int]:
    """One fitted deck's T10, and the same stretch's T10 under a uniform key (the chance floor)."""
    name, seed = job
    flat = _TEXTS[name]
    rng = np.random.default_rng(seed)
    s0 = int(rng.integers(0, len(flat) - LEN))
    p = flat[s0 : s0 + LEN]
    pick, restarts = fit_pairs(p, rng=rng)
    c = r511.deck(p, r511.permutations(pick, rng=rng), rng, "plain")
    if not ((c[1:] == c[:-1]) == (pick[p[:-1]] == p[1:])).all():
        raise ValueError("deck doublets do not follow the fitted pairs")
    return r511.isomorphs(c), r511.isomorphs((p + rng.integers(N, size=LEN)) % N), restarts


def main() -> None:
    """Run the STAGE env stage: time one simulation, or fit decks per plaintext and print T10."""
    stage = os.environ["STAGE"]
    c, _ = s1.unsolved()
    lp2 = r511.isomorphs(c)
    _load()
    texts = _TEXTS
    print(f"LP2 T10 {lp2}; plaintext runes " + ", ".join(f"{k} {len(v)}" for k, v in texts.items()), flush=True)
    if stage == "time":
        t = time.time()
        print(one(("Burton", 1)), f"{time.time() - t:.1f} s per simulation", flush=True)
        return
    rules_clean("574")
    with ProcessPoolExecutor(max_workers=12, initializer=_load) as pool:
        for j, name in enumerate(texts):
            jobs = [(name, 574_000 + 1000 * j + k) for k in range(SIMS)]
            t10 = np.array(list(pool.map(one, jobs, chunksize=4)))
            share = float((t10[:, 0] <= lp2).mean())
            print(
                f"{name}: deck T10 mean {t10[:, 0].mean():.1f}, min {t10[:, 0].min()}, share <= {lp2} {share:.4f}; "
                f"uniform-key floor mean {t10[:, 1].mean():.1f}, min {t10[:, 1].min()}; restarted {(t10[:, 2] > 0).sum()}; excluded {share < 0.01}",
                flush=True,
            )


if __name__ == "__main__":
    main()
