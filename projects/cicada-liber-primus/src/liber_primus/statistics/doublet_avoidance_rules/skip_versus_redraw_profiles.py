"""Roadmap #023.2: whether the match profile at lags 2-10 tells the skip rule (the key advances past a would-be
doublet) from the redraw rule (a fresh random key value, the key not advanced), by a linear discriminant on
simulated English of the unsolved pages' length, then the pages' own profile classified.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.skip_versus_redraw_profiles
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import historical_machines as z1
from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

N = lp.N
RATE = 0.81
LAGS = range(2, 11)
POWER = 0.75


def redraw(p: list[int], k: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Encipher p with the redraw rule: a fresh random key value at a would-be doublet."""
    out = []
    for j, pr in enumerate(p):
        c = (pr + int(k[j])) % N
        if out and c == out[-1] and rng.random() < RATE:
            while c == out[-1]:
                c = (pr + int(rng.integers(N))) % N
        out.append(c)
    return out


def profile(segs: list[np.ndarray]) -> np.ndarray:
    """Return the match rates at the lags in LAGS pooled over the segments."""
    return np.array([np.mean(np.concatenate([s[d:] == s[:-d] for s in segs])) for d in LAGS])


def _text(job: tuple[str, int]) -> tuple[str, np.ndarray]:
    rule, t = job
    plain, _ = z1.SIM_INPUT
    rng = np.random.default_rng(10_000 * (rule == "redraw") + t)
    segs = []
    for seg in plain:
        p = [int(x) for x in seg[t]]
        k = rng.integers(0, N, 2 * len(p) + 2)
        segs.append(np.array(k1.encipher(plain=p, k=k, off=0, rate=RATE) if rule == "skip" else redraw(p, k, rng)))
    return rule, profile(segs)


def main() -> None:
    """Fit the skip-versus-redraw discriminant on simulated English and classify the pages."""
    rng = np.random.default_rng(3301)
    c, _, _ = z1.observed()
    plain, sts = z1.windows(lengths=[len(s) for s in c], rng=rng)
    with ProcessPoolExecutor(max_workers=12, initializer=z1._init, initargs=(plain, sts)) as pool:
        res = list(pool.map(_text, [(r, t) for r in ("skip", "redraw") for t in range(e1.TEXTS)], chunksize=8))
    x = {r: np.array([v for rr, v in res if rr == r]) for r in ("skip", "redraw")}
    half = e1.TEXTS // 2
    train = {r: v[:half] for r, v in x.items()}
    mu = {r: v.mean(axis=0) for r, v in train.items()}
    cov = np.cov(np.vstack([v - mu[r] for r, v in train.items()]).T)
    w = np.linalg.solve(cov, mu["skip"] - mu["redraw"])
    cut = float(w @ (mu["skip"] + mu["redraw"]) / 2)
    acc = np.mean([*(x["skip"][half:] @ w > cut), *(x["redraw"][half:] @ w <= cut)])
    print(f"python {sys.version.split()[0]}; texts {e1.TEXTS} per rule; rate {RATE}; lags {list(LAGS)}")
    for r, v in x.items():
        print(
            f"   {r}: mean match rates " + " ".join(f"{d}:{m:.4f}" for d, m in zip(LAGS, v.mean(axis=0), strict=True))
        )
    obs = profile(c)
    print("   pages: " + " ".join(f"{d}:{m:.4f}" for d, m in zip(LAGS, obs, strict=True)))
    print(f"AB2 held-out discriminant accuracy {acc:.3f} (power at > {POWER})")
    if acc > POWER:
        print(f"   pages classified as {'skip' if obs @ w > cut else 'redraw'} (score {obs @ w - cut:+.4f})")
    else:
        print("   the profile cannot tell the rules apart; the pages are not classified")


if __name__ == "__main__":
    main()
