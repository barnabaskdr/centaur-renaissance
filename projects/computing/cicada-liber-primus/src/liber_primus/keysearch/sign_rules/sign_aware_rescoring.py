"""Roadmap #157: #156's 72 per-word sign controls and 24 unsigned baselines rescored with each word's key sign free
(skip_aware_scorer.py's signs), against a line from the same search on each control's difference-permuted
ciphertext.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.sign_rules.sign_aware_rescoring
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.planted_controls import red_team_sign_layer as r150
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.sign_rules import sign_rules_fresh_seeds as r156

RULES = r150.MECHANISMS[:4]
# #158 reruns this with a longer candidate list
SCALE = int(os.environ.get("SCALE", "1"))
# #160: the sign-aware GPU prefilter
SIGNS = os.environ.get("SIGNS") == "1"


def _search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int) -> float:
    best = -99.0
    for form in r91.FORMS:
        offs = sk.candidates(
            family="text", c=c, widx=widx, k=k, form=form, excl=excl, scale=SCALE, windows=2, signs=SIGNS
        )
        sc = sk.programme_at(
            c=c, widx=widx, k=k, form=form, offs=offs, excl=excl, slack=sk.SLACK, skips=True, signs=True
        )
        best = max(best, float(sc.max()))
    return best


def _run(item: tuple) -> tuple[float, float]:
    c, widx, held = r150.plant(item)
    k = held.astype(np.int64)
    perm = np.array(dshuffle(c=c, rng=np.random.default_rng((157, item[0]))), dtype=np.int64)
    return _search(c=c, widx=widx, k=k, excl=item[2]), _search(c=perm, widx=widx, k=k, excl=item[2])


def _flipped() -> dict[str, float]:
    ws.use(model="pooled")
    out = {}
    for rule in RULES[1:]:
        minus = words = 0
        for seg in ws.plaintexts(model="pooled"):
            p, widx = map(np.asarray, r100.whole(words=seg))
            sgn = r150._signs(p=p, widx=widx, mech=rule)
            first = np.flatnonzero(np.diff(widx, prepend=-1))
            minus, words = minus + int((sgn[first] < 0).sum()), words + len(first)
        out[rule] = minus / words
    return out


def main() -> None:
    """Rescore every control and its permuted copy, then count controls above the line per rule."""
    items = [i for s in r156.SEEDS for i in r150.plan(seed=s) if i[1] in RULES]
    print(f"python {sys.version.split()[0]}; seeds {r156.SEEDS}; controls {len(items)}; F {lp.F}", flush=True)
    print(f"share of solved words each rule flips: { {r: round(v, 3) for r, v in _flipped().items()} }", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(_run, items))
    line = max(n for _, n in res)
    print(f"line: the highest of {len(res)} permuted-copy maxima, {line:.3f}")
    for item, (sc, null) in zip(items, res, strict=True):
        where = f"segment {item[2]}, {item[3]} :: {item[4]}"
        print(f"   {item[1]:13s} control {item[0]}: {where} → {sc:.3f}; null {null:.3f}")
    for rule in RULES:
        n = sum(sc > line for item, (sc, _) in zip(items, res, strict=True) if item[1] == rule)
        print(f"{rule}: {n} of {len(r156.SEEDS) * 8} above {line:.3f}; covered: {n >= r156.COVERED}")


if __name__ == "__main__":
    main()
