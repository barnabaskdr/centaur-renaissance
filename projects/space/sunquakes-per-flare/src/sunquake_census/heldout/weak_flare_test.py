"""Weak-flare held-out test, frozen in probe.md: flare-centred maps (flare_centred_rerun.py) and detector_retune.py's
picked statistic on the held-out rows below M4.7. plan reuses strong_flare_test.py's selection and null rule with the
class cut reversed; score is strong_flare_test.py's tally at the flare-centred development null maximum.
Usage: weak_flare_test.py plan EVENTS_JSON PLAN_YAML | score PLAN_YAML OUT_DIR"""

import sys
import tempfile
from pathlib import Path

import yaml

from sunquake_census.heldout import strong_flare_test as strong

THRESHOLD = 1.7606  # the highest of the 20 development nulls on flare-centred maps (h1/ref, centring_comparison.py)


def plan(events: str, out: str) -> None:
    """Write the held-out rows below strong.MIN_CLASS, each with its flare-free null onsets."""
    cut = strong.MIN_CLASS
    vars(strong)["MIN_CLASS"] = 0.0
    with tempfile.NamedTemporaryFile(suffix=".yaml") as tmp:
        strong.plan(events=events, out=tmp.name)
        with open(tmp.name) as fh:
            rows = [e for e in yaml.safe_load(fh)["events"] if strong._class(e["goes"]) < cut]
    Path(out).write_text(
        yaml.safe_dump({"seed": strong.blind.SEED, "held_out_weak": len(rows), "events": rows}, sort_keys=False)
    )
    print(f"✅ {len(rows)} held-out flares below M4.7, {sum(len(e['nulls']) for e in rows)} nulls")


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan(events=sys.argv[2], out=sys.argv[3])
    else:
        vars(strong)["THRESHOLD"] = THRESHOLD
        strong.tally(plan_path=sys.argv[2], out=Path(sys.argv[3]))
