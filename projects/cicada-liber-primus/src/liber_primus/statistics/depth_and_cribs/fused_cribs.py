"""Round #534: #521's and #528's cribs rewritten as #532 fuses plaintext (THE, AND, OF and HE as one rune prefixed to
the next word), each also with a fused proclitic before its first word, scored on partners by MODEL. Plants are the
fused novel. Stages: nulls, controls, plants, real, runon-controls, runon-plants, runon-real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.fused_cribs
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.statistics.depth_and_cribs import crib_placement as r521
from liber_primus.statistics.depth_and_cribs import crib_run_on_key as r528
from liber_primus.statistics.depth_and_cribs import fused_depth_test as f533
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.shared_machinery import page_alignment_battery as b
from liber_primus.statistics.word_insertion_nulls import fused_style_fit as f532

MODEL = "518"  # #533: no calibrated fused model reached its plant line
LM = {"fused": f533.LM, "518": p.LM}[MODEL]
FUNCTION = [runes(w) for w in sorted(f532.FORMS[f533.FORM])]
PROCLITICS = sorted({w[0] for w in FUNCTION})
_unfused_cribs = r521.crib_list


def fused(ws: list[list[int]]) -> list[list[int]]:
    """A function word fuses onto the next crib word; a trailing one fuses outside the crib, so it is dropped."""
    out, carry = [], []
    for k, w in enumerate(ws):
        if w in FUNCTION:
            if k + 1 < len(ws):
                carry += w[:1]
            continue
        out.append(carry + w)
        carry = []
    return out


def crib_list() -> dict[str, list[list[int]]]:
    """Each crib fused, and again with each proclitic rune before its first word, under #521's size floor."""
    out, seen = {}, set()
    for name, ws in _unfused_cribs().items():
        base = fused([list(w) for w in ws])
        if not base:
            continue
        for tag, lead in [("", [])] + [(f" +{r}", [r]) for r in PROCLITICS]:
            v = [lead + base[0], *base[1:]]
            key = tuple(map(tuple, v))
            if len(v) >= 2 and sum(map(len, v)) >= r521.MIN_RUNES and key not in seen:
                seen.add(key)
                out[f"{name} fused{tag}"] = v
    return out


def score521(task: tuple) -> float:
    """Score one page-restart crib task under the fused model."""
    crib, a, b_, sign, base = task
    return r521.crib_score(crib, a=a, b_=b_, base=base, lmb=LM, sign=sign, band=r521.BAND, skip=p.SKIP)


def score528(task: tuple) -> float:
    """Score one run-on crib task under the fused model."""
    crib, a, seg, sign, base, band = task
    return r521.crib_score(crib, a=a, b_=seg, base=base, lmb=LM, sign=sign, band=band, skip=p.SKIP)


def run521(tasks: list[tuple]) -> np.ndarray:
    """Score page-restart crib tasks across the process pool."""
    with ProcessPoolExecutor(p.JOBS) as pool:
        return np.array(list(pool.map(score521, tasks, chunksize=64)))


def run528(tasks: list[tuple]) -> np.ndarray:
    """Score run-on crib tasks across the process pool."""
    with ProcessPoolExecutor(p.JOBS) as pool:
        return np.array(list(pool.map(score528, tasks, chunksize=16)))


r521.crib_list = crib_list  # ty: ignore[invalid-assignment]  # deliberate override: the fused crib list
r521.run = run521  # ty: ignore[invalid-assignment]  # deliberate override: MODEL's scorer
r528.run = run528  # ty: ignore[invalid-assignment]  # deliberate override: MODEL's scorer
r528.NULL = b.OUT / "r534_runon_null.npz"
_flat = f533.fused_flat()
p.HELD = _flat[len(_flat) // 2 :]


def main() -> None:
    """Run the STAGE env stage: nulls, controls, plants, real, or the runon variants."""
    stage = os.environ["STAGE"]
    c, lay = p.s1.unsolved()
    ctl = p.s1.english_controls(lay)["C1 uniform key, skip"]
    if stage == "nulls":
        r521.nulls(c, lay, "r534_null.npz")
    elif stage == "controls":
        r521.report(ctl, saved=r521.nulls(ctl, lay, "r534_null_ctl.npz"))
    elif stage == "plants":
        os.environ["STYLE"] = "novel"
        r521.stage_plants(lay, dict(np.load(b.OUT / "r534_null.npz")))
    elif stage == "real":
        b.rules_clean("534")
        places, t, owner, _, _ = r521.design(c, lay=lay)
        r521.report(c, saved=dict(np.load(b.OUT / "r534_null.npz")) | {"places": places, "t": t, "owner": owner})
    elif stage == "runon-controls":
        r528.stage_score(ctl, lay=lay, save=True)
    elif stage == "runon-plants":
        r528.stage_plants(lay, "novel", float(np.load(r528.NULL)["bar"]))
    elif stage == "runon-real":
        b.rules_clean("534")
        r528.stage_score(c, lay=lay, save=False, fixed=float(np.load(r528.NULL)["bar"]))
    else:
        raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
