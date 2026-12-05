"""Jump-centred against flare-centred maps on the 30 spent development rows, frozen before flare_centred_rerun.py runs:
detector_retune.py's statistic per window in each run, detections counted above each run's own highest null, and the
site rule detecting more flares kept for the next held-out test. Usage: centring_comparison.py JUMP_DIR REF_DIR
(each holds blind.jsonl and maps/ from development_rerun.py or flare_centred_rerun.py)"""

import sys
from pathlib import Path

import numpy as np

from sunquake_census.heldout.detector_retune import labels, score


def _values(d: Path) -> dict[str, tuple[str, float]]:
    kind = labels(d)
    out = {}
    for p in sorted((d / "maps").glob("*.npz")):
        key = p.stem.split("_", 1)[1]
        if key in kind:
            m = np.load(p)
            out[key] = (
                kind[key],
                score(m["5-7"].astype(np.float32), int(m["pre"]), int(m["i_fl"]), None, (-5, 30), "top"),
            )
    return out


def main() -> None:
    """Print each flare's value under both rules, each rule's null maximum and detections, and the kept rule."""
    runs = {name: _values(Path(p)) for name, p in zip(("jump", "ref"), sys.argv[1:3], strict=True)}
    flares = sorted(k for k in runs["jump"] if runs["jump"][k][0] == "flare" and k in runs["ref"])
    found = {}
    for name, v in runs.items():
        line = max(x for kind, x in v.values() if kind == "null")
        found[name] = sum(v[k][1] > line for k in flares)
        print(f"{name}: null maximum {line:.2f}; {found[name]} of {len(flares)} shared flares above it")
    for k in flares:
        print(f"  {k}: jump {runs['jump'][k][1]:.2f}, ref {runs['ref'][k][1]:.2f}")
    print(f"kept site rule: {'ref' if found['ref'] > found['jump'] else 'jump'} (decides)")


if __name__ == "__main__":
    main()
