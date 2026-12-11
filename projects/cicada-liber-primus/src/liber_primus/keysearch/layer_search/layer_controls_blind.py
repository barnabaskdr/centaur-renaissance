"""Roadmap #151: #150's planted CIRCUMFERENCE and DIVINITY layer controls searched against the held stream with the
layer added at each of its phases; the extension finds a layer if 7 of 8 controls clear -4.908 at their best.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.layer_controls_blind
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.planted_controls import red_team_blind_test as r139
from liber_primus.keysearch.planted_controls import red_team_sign_layer as r150
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws


def _run(job: tuple[tuple, int]) -> float:
    item, phase = job
    c, widx, held = r150.plant(item)
    lay = e1.key_array(name=item[1], n=len(item[1]))
    k = held.astype(np.int64) + lay[(phase + np.arange(len(held))) % len(lay)]
    sc, _ = sk.search_skip(family="text", c=c, widx=widx, k=k, excl=item[2], forms=tuple(r91.FORMS), scale=1, windows=2)
    return sc


def main() -> None:
    """Search every layer control at every phase and report best phases and found counts."""
    items = [i for i in r150.plan(seed=150) if i[1] in r150.MECHANISMS[4:]]
    jobs = [(i, ph) for i in items for ph in range(len(i[1]))]
    print(f"python {sys.version.split()[0]}; controls {len(items)}; searches {len(jobs)}; line {r139.LINE}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(_run, jobs))
    best: dict[int, list[float]] = {}
    for (item, _), sc in zip(jobs, res, strict=True):
        best.setdefault(item[0], []).append(sc)
    for item in items:
        scores = best[item[0]]
        top = int(np.argmax(scores))
        print(
            f"   {item[1]:13s} control {item[0]}: planted phase {item[8] % len(item[1])}, best phase {top}"
            f" → {scores[top]:.3f}; next best {sorted(scores)[-2]:.3f}"
        )
    for mech in r150.MECHANISMS[4:]:
        found = sum(max(best[i[0]]) > r139.LINE for i in items if i[1] == mech)
        print(f"{mech}: {found} of {r139.EACH} above {r139.LINE}; found: {found >= r139.COVERED}")


if __name__ == "__main__":
    main()
