"""Roadmap #158, step 1: where #157's sign controls' true offsets rank in the unsigned GPU prefilter, per window, as
the best rank of the starts off to off + SLACK; then, per rule, how many fall within 1, 4 and 16 candidate lists.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.sign_rules.sign_control_prefilter_ranks
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.planted_controls import red_team_sign_layer as r150
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws
from liber_primus.keysearch.sign_rules import sign_aware_rescoring as r157
from liber_primus.keysearch.sign_rules import sign_rules_fresh_seeds as r156

SCALES = (1, 4, 16)
# #160 reruns this with the sign-aware prefilter
SIGNS = os.environ.get("SIGNS") == "1"


def _rank(g: np.ndarray, off: int) -> int:
    best = g[off : off + sk.SLACK + 1].max()
    return int((g > best).sum())


def _run(item: tuple) -> int:
    c, widx, held = r150.plant(item)
    k = held.astype(np.int64)
    room = 3 * len(c)
    off = room + int(item[5] * (len(held) - 2 * room))
    n, kx, a, b = len(k) - len(c), gs.key(k=k), slice(0, r99.PRE), slice(r99.PRE, 2 * r99.PRE)
    shift = r99.PRE - int((c[a] == lp.F).sum())
    ranks = []
    for form in r91.FORMS:
        ranks.append(
            _rank(g=sk.plain(family="text", c=c, widx=widx, k=k, form=form, excl=item[2], signs=SIGNS), off=off)
        )
        g = gs.scores(c=c[b], widx=widx[b], k=kx, form=form, offs=np.arange(n) + shift, excl=item[2], signs=SIGNS)
        ranks.append(_rank(g=g, off=off))
    return min(ranks)


def main() -> None:
    """Rank each control's true offset in the prefilter and count those within each list scale."""
    items = [i for s in r156.SEEDS for i in r150.plan(seed=s) if i[1] in r157.RULES]
    print(f"python {sys.version.split()[0]}; controls {len(items)}; candidates per list {sk.CANDIDATES}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        ranks = list(pool.map(_run, items))
    for item, r in zip(items, ranks, strict=True):
        print(f"   {item[1]:13s} control {item[0]}: segment {item[2]}, {item[3]} :: {item[4]}; best rank {r}")
    for rule in r157.RULES:
        rs = [r for item, r in zip(items, ranks, strict=True) if item[1] == rule]
        held = {s: sum(r < sk.CANDIDATES * s for r in rs) for s in SCALES}
        print(f"{rule}: within scale {held} of {len(rs)}; ranks {sorted(rs)}")


if __name__ == "__main__":
    main()
