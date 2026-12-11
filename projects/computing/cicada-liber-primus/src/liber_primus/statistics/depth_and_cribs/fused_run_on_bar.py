"""Round #535: #534's run-on fused cribs with a bar the gated control does not set. A second control (the novel's
second half under a fresh key with the skip rule) sets the bar by #528's resampling; #534's placements are gated
against it. Stages: control2, gate, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.fused_run_on_bar
"""

import os

import numpy as np

from liber_primus.statistics.depth_and_cribs import crib_run_on_key as r528
from liber_primus.statistics.depth_and_cribs import fused_cribs as _fused  # noqa: F401 import applies its patches
from liber_primus.statistics.depth_and_cribs import two_text_depth as p

BAR = p.b.OUT / "r535_bar.npz"
r528.NULL = p.b.OUT / "r535_control2.npz"


def control2(lay) -> np.ndarray:
    """English from the novel's second half, enciphered per unsolved segment under fresh uniform keys."""
    words = p.english()
    flat = np.concatenate([np.array(w) for w in words[len(words) // 2 :]]).astype(np.int64)
    rng, out, at = np.random.default_rng(5350), [], 0
    for s in np.unique(lay.seg):
        n = int((lay.seg == s).sum())
        out.append(p.enciphered(flat[at : at + n], key=rng.integers(p.N, size=3 * n), sign=1)[:n])
        at += n
    return np.concatenate(out)


def main() -> None:
    """Run the STAGE env stage: control2, gate or real."""
    stage = os.environ["STAGE"]
    c, lay = p.s1.unsolved()
    if stage == "control2":
        r528.stage_score(control2(lay), lay=lay, save=True)
        np.savez(BAR, bar=float(np.load(r528.NULL)["bar"]))
        return
    level = float(np.load(BAR)["bar"])
    if stage == "gate":
        ctl = p.s1.english_controls(lay)["C1 uniform key, skip"]
        _, _, owner, _, _ = r528.design(ctl, lay=lay, rng=np.random.default_rng(5280))
        stat = r528.stat(np.load(p.b.OUT / "r534_runon_null.npz")["ctl"], owner)
        top = max(stat.values())
        print(f"bar {level:.4f}; #534 control's largest placement {top:.4f}: {'pass' if top < level else 'fail'}")
        return
    if stage == "real":
        p.b.rules_clean("535")
        r528.stage_score(c, lay=lay, save=False, fixed=level)


if __name__ == "__main__":
    main()
