"""Quake-vs-flare test, frozen in probe.md: does the flare-minus-null score rank catalogued sunquakes above flares
Sharykin & Kosovichev found quiet? plan lists their unconfirmed rows and eight quakes outside their table with nulls;
run maps them flare-centred with the ranged fetch; score applies the test. Commands: plan EVENTS_JSON PLAN_YAML,
run K/OF PLAN_YAML KERNELS_YAML OUT_DIR SCRATCH, score PLAN_YAML OUT_DIR."""

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import beta, mannwhitneyu

from sunquake_census.heldout import blind_recovery_test as blind
from sunquake_census.heldout import development_rerun as dev
from sunquake_census.heldout import flare_centred_rerun as centred
from sunquake_census.heldout.detector_retune import score as variant
from sunquake_census.sources import ranged_fetch as ranged

# Published quakes outside Sharykin & Kosovichev's table; onset, class, region and position from HEK's SWPC rows.
QUAKES = [
    ("2011-09-06T22:12:00", "X2.1", 11283, (286.5, 118.1)),
    ("2012-07-04T09:47:00", "M5.3", 11515, (275.0, -371.7)),
    ("2013-02-17T15:45:00", "M1.9", 11675, (-357.0, 307.9)),
    ("2013-07-08T01:13:00", "C9.7", 11785, (49.2, -174.7)),
    ("2013-11-07T14:15:00", "M2.4", 11890, (-370.0, -274.2)),
    ("2014-01-07T10:07:00", "M7.2", 11944, (-182.1, -158.9)),
    ("2014-02-07T10:25:00", "M1.9", 11968, (769.0, 216.5)),
    ("2014-12-20T00:11:00", "X1.8", 12242, (371.6, -328.6)),
]
T = 0.3949440062046051  # 95th percentile of the 380 null-minus-null differences on the flare-centred development maps
ALPHA, MIN_QUAKES, MIN_UNCONFIRMED = 0.05, 6, 10


def plan(events: str, out: str) -> None:
    """List the unconfirmed rows by blind_recovery_test.py's eligibility and the eight quakes, each with null onsets."""
    with open(events) as fh:
        evs = json.load(fh)
    rows = [
        {"kind": "unconfirmed", "onset": e["start"], "goes": e["goes"], "ar": e["ar"], "hpc": e["pos"]["hpc"]}
        for e in evs
        if e["holog"] != "+" and e["dist"] <= blind.MAX_DIST and e["ar"] != blind.DEV_AR and e["pos"]
        and abs(math.hypot(*e["pos"]["hpc"]) - e["dist"]) <= blind.MAX_TABLE_GAP
    ]  # fmt: skip
    rows += [{"kind": "quake", "onset": t, "goes": g, "ar": ar, "hpc": list(hpc)} for t, g, ar, hpc in QUAKES]
    table = [datetime.fromisoformat(e["start"]) for e in evs] + [datetime.fromisoformat(q[0]) for q in QUAKES]
    for r in sorted(rows, key=lambda r: r["onset"]):
        t = datetime.fromisoformat(r["onset"])
        r["id"], r["nulls"] = t.strftime("%Y%m%d_%H%M"), []
        for h in blind.NULL_OFFSETS_H:
            n = t + timedelta(hours=h)
            lo, hi = n - timedelta(minutes=blind.BEFORE_MIN + 60), n + timedelta(minutes=125 - blind.BEFORE_MIN)
            busy = [x for x in blind._hek(lo, end=hi, frm="SWPC") if x.get("ar_noaanum") in (r["ar"], r["ar"] % 10000)]
            if not busy and not any(lo <= s <= hi for s in table):
                r["nulls"].append(n.isoformat())
            time.sleep(0.5)
        print(r["id"], r["kind"], r["goes"], r["ar"], "nulls", len(r["nulls"]), flush=True)
    rows.sort(key=lambda r: r["onset"])
    Path(out).write_text(yaml.safe_dump({"events": rows}, sort_keys=False))


def run(shard: str, *, plan_path: str, kernels: str, out: Path, scratch: Path) -> None:
    """Map this shard's rows flare-centred, fetching only each frame's patch rows, into OUT_DIR/sK."""
    k, of = map(int, shard.split("/"))
    with open(plan_path) as fh:
        rows = yaml.safe_load(fh)["events"][k::of]
    sub = out / f"s{k}"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "data/h1/plan.yaml").write_text(yaml.safe_dump({"events": rows}, sort_keys=False))
    site: list = []
    to_hpc = blind._to_hpc
    vars(blind)["_to_hpc"] = lambda *a: site.append((to_hpc(*a), a[2])) or site[-1][0]

    def fetch(paths: list[str], names: list[Path]) -> None:
        ref, k0 = site[-1]
        row = round(float(k0["CRPIX2"]) - 1 - ref[1] / float(k0["CDELT1"]))
        todo = [(p, n) for p, n in zip(paths, names, strict=True) if not n.exists()]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(
                pool.map(
                    lambda pn: ranged.fetch(url=f"https://jsoc1.stanford.edu{pn[0]}", dest=pn[1], centre=row), todo
                )
            )

    vars(blind)["_fetch"], vars(blind)["_localise"] = fetch, centred._at_ref
    dev.run(str(sub / "data/h1/plan.yaml"), kernels, sub, scratch / f"s{k}")


def _stat(path: Path) -> float:
    d = np.load(path)
    return variant(d["5-7"].astype(np.float32), int(d["pre"]), int(d["i_fl"]), None, (-5, 30), "top")


def _cp(k: int, *, n: int) -> str:
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f"{k} of {n} (95% {lo:.0%}-{hi:.0%})"


def score(plan_path: str, *, out: Path) -> None:
    """Print each row's flare-minus-null difference D, the rank test of quakes over unconfirmed and the verdict."""
    with open(plan_path) as fh:
        kind = {e["id"]: e["kind"] for e in yaml.safe_load(fh)["events"]}
    d: dict[str, list[float]] = {"quake": [], "unconfirmed": []}
    for sub in sorted(out.glob("s*")):
        maps = {m.stem.split("_", 1)[1]: m for m in (sub / "maps").glob("*.npz")}
        for ln in (sub / "blind.jsonl").read_text().splitlines():
            r = json.loads(ln)
            keys = [r.get(w, {}).get("onset", "").replace(":", "") for w in ("flare", "null")]
            if all(r.get(w, {}).get("status") == "scored" for w in ("flare", "null")) and all(x in maps for x in keys):
                v = _stat(maps[keys[0]]) - _stat(maps[keys[1]])
                d[kind[r["id"]]].append(v)
                print(f"{kind[r['id']]:11s} {r['id']} D {v:+.3f}")
    q, u = d["quake"], d["unconfirmed"]
    print(f"scored quakes {len(q)}, unconfirmed {len(u)}")
    print(
        f"D > {T:.3f}: quakes {_cp(sum(v > T for v in q), n=len(q))}, unconfirmed {_cp(sum(v > T for v in u), n=len(u))}"
    )
    if len(q) < MIN_QUAKES or len(u) < MIN_UNCONFIRMED:
        print("verdict: inconclusive (too few scored rows)")
        return
    p = float(mannwhitneyu(q, u, alternative="greater").pvalue)
    print(f"Mann-Whitney U, quakes above unconfirmed: p {p:.4f}")
    print(f"verdict: {'pass' if p < ALPHA else 'fail'}")


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan(events=sys.argv[2], out=sys.argv[3])
    elif sys.argv[1] == "run":
        run(sys.argv[2], plan_path=sys.argv[3], kernels=sys.argv[4], out=Path(sys.argv[5]), scratch=Path(sys.argv[6]))
    else:
        score(sys.argv[2], out=Path(sys.argv[3]))
