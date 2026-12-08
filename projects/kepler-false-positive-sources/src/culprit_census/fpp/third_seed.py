"""Third-seed FPP on the seven KOIs the second seed left open, frozen in probe.md: each family's 10^6 draws split into
CHUNKS[koi] equal chunks, each its own process with seed SEED3 * 100 + chunk, combined exactly by log-mean-exp.
Arguments: run [DEADLINE_S] (resumable, launching nothing after the deadline) | combine"""

import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from culprit_census.fpp import clipped_family as fpp_clip
from culprit_census.fpp import family_split as fpp_split
from culprit_census.fpp import second_seed_cached as fpp_seed2_cached
from culprit_census.fpp import triceratops_fpp as fpp

SEED3 = 20261119  # the second seed, 20261116, plus three
OUT = Path("out/fpp_seed3")
ARGS = ["out/vetting_2026-11-13.txt", "out/census_all.jsonl", "out/culprit_gaia.csv"]
CLIPPED = {"K04164.01", "K04948.01"}  # the outlier scan's clipped KOIs among the seven
# Chunks per family keep every process near ten minutes, from each KOI's single-process seconds in out/fpp/.
CHUNKS = {"K04397.01": 10, "K04164.01": 5, "K08079.01": 4, "K02752.01": 2, "K02139.01": 1, "K04948.01": 1,
          "K05784.01": 1}  # fmt: skip
WORKERS = 11


def _kepid() -> dict:
    return {r["koi"]: r["kepid"] for r in map(json.loads, open(ARGS[1]))}


def _jobs() -> list[tuple[str, str, int]]:
    kep = _kepid()
    jobs = [(k, f, c) for k in CHUNKS for f in fpp_split.FAMILIES for c in range(CHUNKS[k])]
    return [j for j in jobs if not (OUT / f"c{j[2]}" / f"scen_{kep[j[0]]}_{j[1]}.csv").exists()]


def run(deadline_s: float) -> None:
    """Run the missing chunk-family jobs, largest KOI first, launching none after the deadline."""
    start, live, todo = time.time(), [], _jobs()
    while todo or live:
        live = [p for p in live if p.poll() is None]
        if todo and len(live) < WORKERS and time.time() - start < deadline_s:
            koi, fam, c = todo.pop(0)
            (OUT / f"c{c}").mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "culprit_census.fpp.third_seed", "one", koi, fam, str(c)]
            with open(OUT / f"c{c}" / f"{koi}_{fam}.log", "w") as log:
                live.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
            continue
        if not live:
            break
        time.sleep(5)
    print(f"{len(_jobs())} jobs left after {time.time() - start:.0f} s", flush=True)


def one(koi: str, *, fam: str, c: int) -> None:
    """One family's chunk: the recorded clipped or split fit with this chunk's seed and draw count."""
    module = fpp_clip if koi in CLIPPED else fpp_split
    vars(module)["FAMILY"], vars(module)["PREFIX"] = fam, str(OUT / f"c{c}" / "scen")
    vars(fpp)["SEED"], vars(fpp)["N_DRAWS"] = SEED3 * 100 + c, 1_000_000 // CHUNKS[koi]
    setattr(fpp, "target", fpp_clip._Clipped if module is fpp_clip else fpp_split._Family)  # noqa: B010 ty rejects it
    sys.argv = [sys.argv[0], *ARGS, str(OUT / f"c{c}" / f"{koi}_{fam}.jsonl"), koi]
    fpp.main()


def combine() -> None:
    """Write each scenario's chunk lnZ, log-mean-exp combined to OUT/scen_<kepid>_<family>.csv."""
    kep = _kepid()
    for koi, k in CHUNKS.items():
        for fam in fpp_split.FAMILIES:
            lnz = defaultdict(list)
            for c in range(k):
                with open(OUT / f"c{c}" / f"scen_{kep[koi]}_{fam}.csv") as fh:
                    for r in csv.DictReader(fh):
                        lnz[r["scenario"]].append(float(r["lnZ"]))
            with open(OUT / f"scen_{kep[koi]}_{fam}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["scenario", "lnZ"])
                for scen, zs in lnz.items():
                    if len(zs) != k:
                        raise SystemExit(f"{koi} {fam} {scen}: {len(zs)} of {k} chunks")
                    top = max(zs)
                    mean = top + math.log(sum(math.exp(z - top) for z in zs) / k) if math.isfinite(top) else top
                    w.writerow([scen, mean])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "one":
        for method in ("query_region", "query_object"):
            setattr(fpp_seed2_cached.Catalogs, method, fpp_seed2_cached._cached(
                name=method, call=getattr(fpp_seed2_cached.Catalogs, method)))  # fmt: skip
        tpf = fpp_seed2_cached._cached(name="tpf", call=fpp_seed2_cached.lightkurve.search_targetpixelfile)
        fpp_seed2_cached.lightkurve.search_targetpixelfile = tpf
        one(sys.argv[2], fam=sys.argv[3], c=int(sys.argv[4]))
    elif sys.argv[1] == "run":
        run(float(sys.argv[2]) if len(sys.argv) > 2 else 1200)
    else:
        combine()
