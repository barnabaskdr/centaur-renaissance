"""Development rerun of the 30 spent blind windows with acoustic_holography.py's scoring in place of
time_distance_egression.py's: blind_recovery_test.py's fetch, site and null rules run unchanged; each window records
both bands' ratios, and its ratio maps over the valid centre in OUT_DIR/maps/, so detectors are retuned on the Mac.
Usage: development_rerun.py run PLAN_YAML KERNELS_YAML OUT_DIR SCRATCH | kernels KERNEL_DIR KERNELS_YAML"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from sunquake_census.heldout import blind_recovery_test as blind
from sunquake_census.method import acoustic_holography as holography

BANDS = ("5-7", "3-5")  # the first is the detection band blind_recovery_test.py records as "ratio"
SCORES: list[dict] = []
MAPS: list[dict] = []


def _patch(files: list[str], keys: dict, lon_w: float, lat: float) -> tuple[np.ndarray, list[str]]:
    return holography.patch(files, keys=keys, lon_w=lon_w, lat=lat, n=holography.N)


def _score(cube: np.ndarray, ker: dict, i_fl: int) -> tuple[float]:
    n = holography.N
    yy, xx = np.indices((n, n)) - n / 2
    site = np.hypot(yy, xx) * holography.STEP_DEG * holography.MM_PER_DEG <= holography.SITE_MM
    m = slice(holography.HALF, n - holography.HALF)
    out: dict = {}
    maps: dict[str, np.ndarray | int] = {"i_fl": i_fl}
    for name in BANDS:
        h = holography.egression(holography.band(cube, *holography.BANDS[name]), ker=np.array(ker[name], np.float32))
        snap, pre = holography.snapshot(h, i_fl=i_fl)
        maps |= {name: snap[:, m, m].astype(np.float16), "pre": pre}
        ref = float(np.percentile(snap[:pre][:, m, m], 99.9))
        after = range(max(i_fl - 5, 0), min(i_fl + 30, len(cube) - holography.MAX_LAG))
        out[name] = max(float(snap[j][site].max()) for j in after) / ref
    SCORES.append(out)
    MAPS.append(maps)
    return (out[BANDS[0]],)


def run(plan: str, kernels: str, out: Path, scratch: Path) -> None:
    """Run blind_recovery_test.py's loop with holography scoring, adding band ratios to OUT_DIR/bands.jsonl."""
    vars(blind)["patch"], vars(blind)["bandpass"], vars(blind)["score"] = _patch, lambda c: c, _score
    out.mkdir(parents=True, exist_ok=True)
    window = blind.window

    def logged(*a, **k) -> dict:
        SCORES.clear()
        MAPS.clear()
        row = window(*a, **k)
        if MAPS:
            n = len((out / "bands.jsonl").read_text().splitlines()) if (out / "bands.jsonl").exists() else 0
            (out / "maps").mkdir(exist_ok=True)
            np.savez_compressed(out / "maps" / f"{n:03d}_{row['onset'].replace(':', '')}.npz", **MAPS[0])
        with open(out / "bands.jsonl", "a") as f:
            f.write(
                json.dumps({"onset": row["onset"], "status": row["status"], **(SCORES[0] if SCORES else {})}) + "\n"
            )
        return row

    vars(blind)["window"] = logged
    blind.run(plan, kernels, out, scratch)


def kernels(kdir: Path, dest: str) -> None:
    """Write acoustic_holography.py's cached disk-centre kernels as YAML for h1, which ships tracked text only."""
    Path(dest).write_text(yaml.safe_dump({b: np.load(kdir / f"kernels_{b}.npy").round(5).tolist() for b in BANDS}))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]))
    else:
        kernels(Path(sys.argv[2]), sys.argv[3])
