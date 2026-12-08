"""Post-hoc: block bootstrap of N4+qN on all 265 confirmatory targets, since c_quiet.py's own per-quake CSV stops
short of its last rows. Rules recomputed from the frozen c_quiet definitions as depletion_matched.py does, each quake
against 20 registered control days; declustering and 30-day blocks as block_bootstrap.py. Run from the probe folder."""

import random

import numpy as np

from quake_precursors.heldout.block_bootstrap import _boot, _decluster
from quake_precursors.heldout.confirm_run import _is_target
from quake_precursors.heldout.depletion_matched import DRAWS, SEED, _definitions

RULE = "N4+qN"


def main() -> None:
    """Print the full and declustered N4+qN block-bootstrap lines."""
    ns = _definitions()
    flags, series, gc, d0, need, ndays = ns["flags"], ns["series"], ns["gc"], ns["D0"], ns["NEED"], ns["arr"].shape[0]
    random.seed(SEED)
    rows = []
    for t, la, lo, mag, _place in ns["eqs"]:
        if abs(la) > 85 or not _is_target({"time": t.isoformat(), "mag": mag}):
            continue
        s, i_ref = series(la, lo), (t.date() - d0).days
        f = flags(s, i_ref)
        if f is None:
            continue
        near = np.array([(e[0].date() - d0).days for e in ns["eqs"] if gc(la, lo, e[1], e[2]) <= 2000])
        idx = np.arange(need, ndays)
        pool = idx[np.all(np.abs(idx[:, None] - near[None, :]) > 30, axis=1)]
        got = [g for i in random.sample(list(pool), min(DRAWS, len(pool))) if (g := flags(s, int(i)))]
        ctrl = float(np.mean([g[RULE][0] for g in got]))
        rows.append({"day": t.date(), "lat": la, "lon": lo, "mag": mag, RULE: (float(bool(f[RULE][0])), ctrl)})
    for label, sub in (("all", rows), ("declustered", _decluster(rows))):
        gap, p, hi, nb = _boot(sub, rule=RULE)
        hits = int(sum(r[RULE][0] for r in sub))
        ctrl = np.mean([r[RULE][1] for r in sub])
        print(
            f"confirmatory 2025-2026 (Noto, recomputed) | {label} | {RULE}: {hits}/{len(sub)} = {hits / len(sub):.3f}, "
            f"controls {ctrl:.3f}, gap {gap:+.3f}, {nb} blocks, block P {p:.3g}, 95% upper bound {hi:+.3f}"
        )


if __name__ == "__main__":
    main()
