"""Roadmap #026.1: round #023.2's skip-against-redraw discriminant at lags 2-10, with each text's key drawn from a
#008.2 text stream at a random offset instead of uniform random runes.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.skip_versus_redraw_text_key
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import historical_machines as z1
from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.doublet_avoidance_rules import skip_versus_redraw_profiles as ab2

STREAMS = [np.asarray(k) for k in k1.text_streams().values()]


def _text(job: tuple[str, int]) -> tuple[str, np.ndarray]:
    rule, t = job
    plain, _ = z1.SIM_INPUT
    rng = np.random.default_rng(20_000 * (rule == "redraw") + t)
    need = sum(2 * len(seg[t]) + 2 for seg in plain)
    pool = [k for k in STREAMS if len(k) > need + 1]
    k = pool[rng.integers(len(pool))]
    pos = int(rng.integers(len(k) - need))
    segs = []
    for seg in plain:
        p = [int(x) for x in seg[t]]
        key = k[pos : pos + 2 * len(p) + 2]
        pos += len(key)
        segs.append(
            np.array(
                k1.encipher(plain=p, k=key, off=0, rate=ab2.RATE) if rule == "skip" else ab2.redraw(p=p, k=key, rng=rng)
            )
        )
    return rule, ab2.profile(segs)


def main() -> None:
    """Fit the skip-versus-redraw discriminant with text-stream keys and classify the pages."""
    rng = np.random.default_rng(3301)
    c, _, _ = z1.observed()
    plain, sts = z1.windows(lengths=[len(s) for s in c], rng=rng)
    with ProcessPoolExecutor(max_workers=4, initializer=z1._init, initargs=(plain, sts)) as pool:
        res = list(pool.map(_text, [(r, t) for r in ("skip", "redraw") for t in range(e1.TEXTS)], chunksize=8))
    x = {r: np.array([v for rr, v in res if rr == r]) for r in ("skip", "redraw")}
    half = e1.TEXTS // 2
    mu = {r: v[:half].mean(axis=0) for r, v in x.items()}
    cov = np.cov(np.vstack([v[:half] - mu[r] for r, v in x.items()]).T)
    w = np.linalg.solve(cov, mu["skip"] - mu["redraw"])
    cut = float(w @ (mu["skip"] + mu["redraw"]) / 2)
    acc = np.mean([*(x["skip"][half:] @ w > cut), *(x["redraw"][half:] @ w <= cut)])
    print(f"python {sys.version.split()[0]}; texts {e1.TEXTS} per rule; rate {ab2.RATE}; streams {len(STREAMS)}")
    for r, v in x.items():
        print(f"   {r}: " + " ".join(f"{d}:{m:.4f}" for d, m in zip(ab2.LAGS, v.mean(axis=0), strict=True)))
    obs = ab2.profile(c)
    print(f"AE1 held-out discriminant accuracy {acc:.3f} (power at > {ab2.POWER})")
    if acc > ab2.POWER:
        print(f"   pages classified as {'skip' if obs @ w > cut else 'redraw'} (score {obs @ w - cut:+.4f})")
    else:
        print("   the profile cannot tell the rules apart under text keys; the pages are not classified")


if __name__ == "__main__":
    main()
