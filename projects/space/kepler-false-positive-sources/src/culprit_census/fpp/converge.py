"""Converge the near-line FPPs, frozen in probe.md: top each KOI up to TOTAL draws per family in seeded chunks,
pool them with its earlier same-method tables by draw-weighted log-mean-exp, and call it where two halves agree.
Arguments: run DEADLINE_S (resumable; none launched after it) | one KOI FAMILY CHUNK | read"""

import csv
import functools
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from probe_common import containers

from culprit_census.fpp import clipped_family as fpp_clip
from culprit_census.fpp import family_split as fpp_split
from culprit_census.fpp import fast_eb_likelihood as eb_first
from culprit_census.fpp import second_seed_cached as fpp_seed2_cached
from culprit_census.fpp import triceratops_fpp as fpp
from culprit_census.fpp.triceratops_fpp import LIKELY, VALIDATED

OUT = Path("out/fpp_converge")
ARGS = ["out/vetting_2026-11-13.txt", "out/census_all.jsonl", "out/culprit_gaia.csv"]
TOTAL = 10_000_000  # ten times the 10^6 draws of every earlier run
TOPUP = {"K03003.01", "K02139.01", "K05784.01", "K07629.01"}  # unresolved at 10^7, topped up to TOPUP_TOTAL
TOPUP_TOTAL = 40_000_000
SEED0 = 2026112000  # chunk c draws with SEED0 + c; earlier seeds were 20261113, 20261116 and 2026111900 + c
CHUNK_S = 300  # target single-core seconds per process, so a 30-minute batch never overruns by more than a chunk
WORKERS = 12  # every core: batches run at nice 15, so foreground work keeps priority
CLIPPED = {"K07709.01", "K02127.01", "K02621.01", "K04164.01", "K04948.01", "K07937.01", "K07950.01"}
# Run order, cheapest calls at stake first; value is the single-process seconds for 10^6 draws of all ten families.
KOIS = {
    "K03940.01": 192, "K03003.01": 497, "K00326.01": 295, "K04948.01": 483, "K02621.01": 910, "K02139.01": 2564,
    "K00326.02": 44, "K05150.01": 142, "K05988.01": 190, "K03129.01": 302, "K05784.01": 393, "K06624.01": 433,
    "K07899.01": 870, "K07629.01": 1907, "K07393.01": 2192, "K02127.01": 2998, "K07937.01": 3649, "K07950.01": 4286,
    "K02752.01": 5645, "K04669.01": 7138, "K07709.01": 8129, "K08079.01": 9467, "K04164.01": 12468,
    "K04397.01": 30795,
}  # fmt: skip


def _kepid() -> dict:
    return {r["koi"]: r["kepid"] for r in map(json.loads, open(ARGS[1]))}


# Opened once per folder: a folder's chunk tables may be loose or packed into zip shards beside an ancestor.
@functools.cache
def _store(folder: Path) -> containers.Store:
    return containers.Store(folder)


def _done(*, folder: Path, kid: str) -> bool:
    return all(f"scen_{kid}_{f}.csv" in _store(folder) for f in fpp_split.FAMILIES)


def _earlier(koi: str, *, kid: str) -> list[tuple[Path, int]]:
    dirs = [Path("out/fpp_clip")] if koi in CLIPPED else []
    dirs.append(Path("out/fpp_seed2/k326_01") if koi == "K00326.01" else Path("out/fpp_seed2"))
    found = [(d, 1_000_000) for d in dirs if _done(folder=d, kid=kid)]
    third = sorted(Path("out/fpp_seed3").glob("c*"))
    parts = [d for d in third if _done(folder=d, kid=kid)]
    return found + [(d, 1_000_000 // len(parts)) for d in parts]


def _plan(koi: str, *, kid: str) -> tuple[int, int]:
    extra = (TOPUP_TOTAL if koi in TOPUP else TOTAL) - sum(n for _, n in _earlier(koi=koi, kid=kid))
    per = next(
        n
        for n in (1_000_000, 500_000, 250_000, 200_000, 100_000)
        if KOIS[koi] / 10 * n / 1e6 <= CHUNK_S or n == 100_000
    )
    return per, math.ceil(extra / per)


def _jobs() -> list[tuple[str, str, int]]:
    kep, jobs = _kepid(), []
    for koi in KOIS:
        _, k = _plan(koi=koi, kid=kep[koi])
        jobs += [(koi, f, c) for c in range(k) for f in fpp_split.FAMILIES]
    return [j for j in jobs if f"{j[0]}/c{j[2]}/scen_{kep[j[0]]}_{j[1]}.csv" not in _store(OUT)]


def run(deadline_s: float) -> None:
    """Run the missing chunk-family jobs in KOIS order, launching none after the deadline."""
    start, live, todo = time.time(), [], _jobs()
    while todo or live:
        live = [p for p in live if p.poll() is None]
        if todo and len(live) < WORKERS and time.time() - start < deadline_s:
            koi, fam, c = todo.pop(0)
            (OUT / koi / f"c{c}").mkdir(parents=True, exist_ok=True)
            with open(OUT / koi / f"c{c}" / f"{fam}.log", "w") as log:
                cmd = [sys.executable, "-m", "culprit_census.fpp.converge", "one", koi, fam, str(c)]
                live.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=lambda: os.nice(15)))
            continue
        if not live:
            break
        time.sleep(5)
    print(f"{len(_jobs())} jobs left after {time.time() - start:.0f} s", flush=True)


def one(koi: str, *, fam: str, c: int) -> None:
    """One family's chunk: the recorded clipped or split fit with this chunk's seed and draw count."""
    module = fpp_clip if koi in CLIPPED else fpp_split
    vars(module)["FAMILY"], vars(module)["PREFIX"] = fam, str(OUT / koi / f"c{c}" / "scen")
    vars(fpp)["SEED"], vars(fpp)["N_DRAWS"] = SEED0 + c, _plan(koi=koi, kid=_kepid()[koi])[0]
    setattr(fpp, "target", fpp_clip._Clipped if module is fpp_clip else fpp_split._Family)  # noqa: B010 ty rejects it
    eb_first.install()
    sys.argv = [sys.argv[0], *ARGS, str(OUT / koi / f"c{c}" / f"{fam}.jsonl"), koi]
    fpp.main()


def _pool(parts: list[tuple[Path, int]], *, kid: str) -> dict:
    acc: dict[str, list[tuple[float, int]]] = {}
    for d, n in parts:
        for f in fpp_split.FAMILIES:
            for r in csv.DictReader(io.StringIO(_store(d).read(f"scen_{kid}_{f}.csv").decode())):
                if r["scenario"] in (f, f + "x2P"):
                    acc.setdefault(r["scenario"], []).append((float(r["lnZ"]), n))
    out = {}
    for scen, zs in acc.items():
        if len(zs) != len(parts):
            raise SystemExit(f"{kid} {scen}: {len(zs)} of {len(parts)} parts")
        finite = [(z, n) for z, n in zs if math.isfinite(z)]
        if finite:
            top = max(z for z, _ in finite)
            out[scen] = top + math.log(sum(n * math.exp(z - top) for z, n in finite) / sum(n for _, n in zs))
    return out


def _call(lnz: dict) -> tuple[float, str]:
    top = max(lnz.values())
    w = {k: math.exp(v - top) for k, v in lnz.items()}
    fpp_ = 1.0 - sum(w.get(k, 0.0) for k in ("TP", "PTP", "DTP")) / sum(w.values())
    return fpp_, "validated" if fpp_ < VALIDATED else "likely planet" if fpp_ < LIKELY else "likely false positive"


def read() -> None:
    """Print each finished KOI's pooled FPP and call, each half's, and whether the halves agree."""
    kep = _kepid()
    for koi in KOIS:
        kid = kep[koi]
        _, k = _plan(koi=koi, kid=kid)
        new = [(OUT / koi / f"c{c}", _plan(koi=koi, kid=kid)[0]) for c in range(k)]
        if not all(_done(folder=d, kid=kid) for d, _ in new):
            print(f"{koi}: unfinished")
            continue
        parts = _earlier(koi=koi, kid=kid) + new
        whole, a, b = _pool(parts=parts, kid=kid), _pool(parts=parts[0::2], kid=kid), _pool(parts=parts[1::2], kid=kid)
        (f0, c0), (fa, ca), (fb, cb) = _call(whole), _call(a), _call(b)
        verdict = c0 if ca == cb == c0 else "unresolved"
        draws = sum(n for _, n in parts)
        print(f"{koi}: {draws:,} draws, FPP {f0:.4g} ({c0}); halves {fa:.4g} ({ca}), {fb:.4g} ({cb}) -> {verdict}")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        for method in ("query_region", "query_object"):
            setattr(fpp_seed2_cached.Catalogs, method, fpp_seed2_cached._cached(
                name=method, call=getattr(fpp_seed2_cached.Catalogs, method)))  # fmt: skip
        tpf = fpp_seed2_cached._cached(name="tpf", call=fpp_seed2_cached.lightkurve.search_targetpixelfile)
        fpp_seed2_cached.lightkurve.search_targetpixelfile = tpf
        one(koi=sys.argv[2], fam=sys.argv[3], c=int(sys.argv[4]))
    elif sys.argv[1] == "run":
        run(deadline_s=float(sys.argv[2]))
    else:
        read()
