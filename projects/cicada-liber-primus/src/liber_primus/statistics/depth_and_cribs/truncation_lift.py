"""Round #572: does #533's untruncated fused model gain real power, or is its 48 of 80 the same lift a longer partner
gives unrelated text? On LP2's own page-pair lengths, the score gain from not cutting pairs to the shorter page is
measured on fused plants under one key and on unrelated control pairs, in null sd units. Stages: real (needs rules).
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.truncation_lift
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.statistics.depth_and_cribs import fused_depth_test as f
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.page_reuse import page_restart_depth as d

CONFIGS, NULL = 240, p.b.OUT / "r533b_null.npz"


def both(task: tuple) -> tuple[float, float]:
    """The pair's score as #533's first branch took it (whole pages) and as its second did (cut to the shorter)."""
    a, b_ = task
    m = min(len(a), len(b_))
    full = p.pair_score(a, b_=b_, lma=f.LM, lmb=f.LM, sign=1, keep=p.KEEP, band=p.SHORT, skip=p.SKIP)
    cut = p.pair_score(a[:m], b_=b_[:m], lma=f.LM, lmb=f.LM, sign=1, keep=p.KEEP, band=p.SHORT, skip=p.SKIP)
    return full, cut


def main() -> None:
    """Measure the score gain of untruncated page pairs on fused plants and control pairs."""
    stage = os.environ["STAGE"]
    _c, lay = p.s1.unsolved()
    plan, order = d.scope_pages(lay), d.orders(lay)
    ctl = p.s1.english_controls(lay)["C1 uniform key, skip"]
    pairs = p.section_pairs(plan)
    lens = [(len(order[g][0]), len(order[h][0])) for _, g, h in pairs]
    print(f"page pairs {len(pairs)}; unequal {sum(a != b for a, b in lens)}", flush=True)
    rng = np.random.default_rng(572)
    flat = f.fused_flat()
    held, half = flat[len(flat) // 2 :], len(ctl) // 2
    plants, nulls, mins = [], [], []
    for k in rng.choice(len(lens), CONFIGS):
        la, lb = lens[k]
        key = rng.integers(p.N, size=3 * max(la, lb))
        at, bt = rng.integers(len(held) - 4000, size=2)
        plants.append(
            (p.enciphered(held[at : at + la], key=key, sign=1), p.enciphered(held[bt : bt + lb], key=key, sign=1))
        )
        i, j = int(rng.integers(half - la)), half + int(rng.integers(len(ctl) - half - lb))
        nulls.append((ctl[i : i + la], ctl[j : j + lb]))
        mins.append(min(la, lb))
    if stage != "real":
        return
    p.b.rules_clean("572")
    with ProcessPoolExecutor(p.JOBS) as pool:
        sp = np.array(list(pool.map(both, plants, chunksize=4)))
        sn = np.array(list(pool.map(both, nulls, chunksize=4)))
    sd = np.interp(mins, p.GRID_SHORT, dict(np.load(NULL))["sd"][0])
    lift_p, lift_n = (sp[:, 0] - sp[:, 1]) / sd, (sn[:, 0] - sn[:, 1]) / sd
    diff = lift_p - lift_n
    t = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
    print(f"lift on plants {lift_p.mean():.3f} sd, on unrelated pairs {lift_n.mean():.3f} sd (null sd units)")
    print(f"plant minus unrelated {diff.mean():+.3f} sd; t {t:.2f} over {len(diff)} configurations; gain {t > 2.33}")
    print(
        f"plant z gap, uncut minus cut, against unrelated: full {sp[:, 0].mean() - sn[:, 0].mean():.4f}, "
        f"cut {sp[:, 1].mean() - sn[:, 1].mean():.4f} (raw score units)",
        flush=True,
    )


if __name__ == "__main__":
    main()
