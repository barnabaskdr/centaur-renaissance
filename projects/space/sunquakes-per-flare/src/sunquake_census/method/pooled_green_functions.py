"""Holography with Green's functions pooled from observations as in Chen & Zhao 2021: centre-to-ring covariances from
the spent windows' flare-free frames, split into sunspot and quiet centres; `save` re-streams them by row range
(ranged_fetch.py). Usage: pooled_green_functions.py save SHARD/OF CUBE_DIR SCRATCH | pool CUBE_DIR KERNELS_NPZ |
score CUBE_DIR KERNELS_NPZ | x93 FRAMES_DIR KEYS_JSON LON_W LAT ONSET_TAI KERNELS_NPZ"""

import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter

from sunquake_census.heldout import blind_recovery_test as blind
from sunquake_census.heldout import development_rerun as dev
from sunquake_census.heldout.detector_retune import score as variant
from sunquake_census.method import acoustic_holography as holography
from sunquake_census.sources import ranged_fetch as ranged

SPOT = 0.5  # fraction of the patch median 3–5 mHz power marking a sunspot pixel; Chen & Zhao split by continuum
SMOOTH = 4  # px Gaussian on the power map: unsmoothed, half the 90th percentile flagged 55–70% of every patch
RUNS = {"ref": "data/h1/plan.yaml", "weak": "data/h1/weak_plan.yaml"}  # spent runs under results/…/h1/, with their plans


def _centre(a: np.ndarray) -> np.ndarray:
    return a[..., holography.HALF : holography.N - holography.HALF, holography.HALF : holography.N - holography.HALF]


def spot_mask(cube: np.ndarray) -> np.ndarray:
    """Valid-centre pixels whose smoothed flare-free 3–5 mHz power is under SPOT of the patch median."""
    p = _centre(gaussian_filter((holography.band(cube, *holography.BANDS["3-5"]) ** 2).mean(axis=0), SMOOTH))
    return p < SPOT * np.median(p)


def _quiet(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    d = np.load(path)
    cube, i_fl = d["cube"], int(d["i_fl"])
    return cube, (cube[:i_fl] if path.stem.endswith("_flare") else cube), i_fl


def _sums(psi: np.ndarray, *, mask: np.ndarray) -> np.ndarray:
    a, t = _centre(psi), len(psi)
    out = np.zeros((2, len(holography.RINGS), holography.MAX_LAG + 2))
    for r, r0 in enumerate(holography.RINGS):
        b = _centre(holography.ring(psi, r0=r0))
        for lag in range(holography.MAX_LAG + 1):
            c = (a[: t - lag] * b[lag:]).mean(axis=0)
            out[0, r, lag], out[1, r, lag] = c[mask].sum(), c[~mask].sum()
    out[0, :, -1], out[1, :, -1] = mask.sum(), (~mask).sum()
    return out


def pool(cubes: Path, dest: Path) -> None:
    """Write pooled spot and quiet kernels per band from every window's flare-free frames, with a split-half check."""
    acc = {b: np.zeros((2, 2, len(holography.RINGS), holography.MAX_LAG + 2)) for b in dev.BANDS}
    for n, path in enumerate(sorted(cubes.glob("*.npz"))):
        _, quiet, _ = _quiet(path)
        mask = spot_mask(quiet)
        for b in dev.BANDS:
            acc[b][n % 2] += _sums(holography.band(quiet, *holography.BANDS[b]), mask=mask)
        print(f"{path.stem}: spot pixels {mask.mean():.0%}", flush=True)
    out = {}
    for b, s in acc.items():
        half = [h[..., :-1] / h[..., -1:] for h in s]
        whole = (s[0] + s[1])[..., :-1] / (s[0] + s[1])[..., -1:]
        for c, name in enumerate(("spot", "quiet")):
            out[f"{b}_{name}"] = (whole[c] / np.linalg.norm(whole[c], axis=1, keepdims=True)).astype(np.float32)
            u, v = (h[c] / np.linalg.norm(h[c], axis=1, keepdims=True) for h in half)
            disk = np.load(f"out/holography/kernels_{b}.npy")
            print(f"{b} {name}: split-half match {(u * v).sum(axis=1).mean():.2f}, "
                  f"match to disk-centre {(out[f'{b}_{name}'] * disk).sum(axis=1).mean():.2f}")  # fmt: skip
    np.savez(dest, **out)


def statistic(cube: np.ndarray, *, i_fl: int, band: str, ker: dict | None) -> float:
    """Return detector_retune.py's picked statistic with pooled spot/quiet or disk-centre kernels per focus pixel."""
    psi = holography.band(cube, *holography.BANDS[band])
    if ker is None:
        h = holography.egression(psi, ker=np.load(f"out/holography/kernels_{band}.npy"))
    else:
        mask = np.zeros(cube.shape[1:], bool)
        _centre(mask)[:] = spot_mask(cube[:i_fl])
        h = np.where(
            mask,
            holography.egression(psi, ker=ker[f"{band}_spot"]),
            holography.egression(psi, ker=ker[f"{band}_quiet"]),
        )
    snap, pre = holography.snapshot(h, i_fl=i_fl)
    return variant(_centre(snap), pre, i_fl, None, (-5, 30), "top")


def score(cubes: Path, kernels: Path) -> None:
    """Print each saved window's statistic under both propagators, then recovery at the 95th-percentile null."""
    ker, vals = dict(np.load(kernels)), {}
    for path in sorted(cubes.glob("*.npz")):
        cube, _, i_fl = _quiet(path)
        vals[path.stem] = {
            g: statistic(cube, i_fl=i_fl, band="5-7", ker=None if g == "disk" else ker) for g in ("disk", "pooled")
        }
        print(path.stem, {g: round(v, 2) for g, v in vals[path.stem].items()}, flush=True)
    for g in ("disk", "pooled"):
        fl = [v[g] for k, v in vals.items() if k.endswith("_flare")]
        nu = sorted(v[g] for k, v in vals.items() if k.endswith("_null"))
        line = nu[int(0.95 * len(nu))]
        print(f"{g}: {sum(x > line for x in fl)} of {len(fl)} flares above the 95th-percentile null {line:.2f} "
              f"({len(nu)} nulls); above the highest null {sum(x > nu[-1] for x in fl)}")  # fmt: skip


def x93(frames: str, *, keys_path: str, lon_w: float, lat: float, onset: str, kernels: Path) -> None:
    """Print the statistic on the X9.3 development window under both propagators."""
    keys = holography._keys(keys_path)
    files = [f for f in sorted(glob.glob(f"{frames}/dop_*.fits")) if holography._trec(f) in keys]
    raw, times = holography.patch(files, keys=keys, lon_w=lon_w, lat=lat, n=holography.N)
    i_fl = next(i for i, t in enumerate(times) if t >= onset)
    ker = dict(np.load(kernels))
    for g in ("disk", "pooled"):
        print(f"X9.3 {g}: {statistic(raw, i_fl=i_fl, band='5-7', ker=None if g == 'disk' else ker):.2f}")


def _jobs() -> list[tuple[str, str, list[float], str]]:
    out = []
    for run, plan in RUNS.items():
        with open(plan) as fh:
            hpc = {e["id"]: (e["onset"], e["hpc"]) for e in yaml.safe_load(fh)["events"]}
        with open(f"out/h1/{run}/blind.jsonl") as fh:
            for line in fh:
                row = json.loads(line)
                for side in ("flare", "null"):
                    if row.get(side, {}).get("status") == "scored":
                        out.append((f"{row['id']}_{side}", row[side]["onset"], hpc[row["id"]][1], hpc[row["id"]][0]))
    return out


def save(shard: str, *, cubes: Path, scratch: Path) -> None:
    """Re-stream this shard's scored spent windows by row range and save each patch cube with its onset frame."""
    k, of = map(int, shard.split("/"))
    cubes.mkdir(parents=True, exist_ok=True)
    site: list = []
    to_hpc = blind._to_hpc
    vars(blind)["_to_hpc"] = lambda *a: site.append((to_hpc(*a), a[2])) or site[-1][0]
    vars(blind)["_localise"] = lambda files, recs, i0, ref: (ref[0], ref[1], 0.0)  # centred on the catalogue site
    vars(blind)["patch"] = dev._patch  # holography's 360 px patch, not egression's 320

    def fetch(paths: list[str], names: list[Path]) -> None:
        (ref, k0) = site[-1]
        row = round(float(k0["CRPIX2"]) - 1 - ref[1] / float(k0["CDELT1"]))
        todo = [(p, n) for p, n in zip(paths, names, strict=True) if not n.exists()]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(
                pool.map(
                    lambda pn: ranged.fetch(url=f"https://jsoc1.stanford.edu{pn[0]}", dest=pn[1], centre=row), todo
                )
            )

    vars(blind)["_fetch"] = fetch
    for key, onset, hpc, ev_onset in _jobs()[k::of]:
        dest = cubes / f"{key}.npz"
        if dest.exists():
            continue
        kk = blind._info(blind._tai(datetime.fromisoformat(ev_onset)), span="45s")[0][0]
        carr = blind._to_hg(*hpc, kk)
        carr = (carr[0] + float(kk["CRLN_OBS"]), carr[1])
        vars(blind)["bandpass"] = lambda c: c
        # B023: each lambda runs within its own iteration
        vars(blind)["score"] = lambda cube, taus, i_fl: np.savez(dest, cube=cube, i_fl=i_fl) or (0.0,)  # noqa: B023
        row = blind.window(datetime.fromisoformat(onset), carr, [], scratch / key)
        print(key, row["status"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "x93":
        x93(
            sys.argv[2],
            keys_path=sys.argv[3],
            lon_w=float(sys.argv[4]),
            lat=float(sys.argv[5]),
            onset=sys.argv[6],
            kernels=Path(sys.argv[7]),
        )
    elif sys.argv[1] == "save":
        save(shard=sys.argv[2], cubes=Path(sys.argv[3]), scratch=Path(sys.argv[4]))
    else:
        {"pool": pool, "score": score}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
