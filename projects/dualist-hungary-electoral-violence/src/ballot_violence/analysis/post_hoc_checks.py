"""Run the post-hoc checks the 2026-11-29 cold read asked for on the frozen tests' final flags; none was preregistered.

Per comparison: shares, the gap among stated units and on 1905's concrete acts, county-stratified permutations, unit,
district-cluster and Newcombe intervals against the frozen 15-point line, election-stratified gaps, contest recodings.
"""

import csv
import math
import random
import sys
from collections import Counter

from ballot_violence.analysis.contested_seats_test import _diff
from ballot_violence.analysis.nationality_margin_test import OUT
from ballot_violence.analysis.town_seats_test import _towns

# Sources of vote counts printed in Budapest, outside the county press.
NATIONAL = ("Hírlap", "Napló", "Pesti", "lmanach")
SEED, ROUNDS, BOOT, LINE = 20261129, 10_000, 5_000, 0.15
FIRST_NINE = {"Csanád", "Békés", "Csongrád", "Hajdú", "Tolna", "Baranya", "Sopron", "Bars", "Torontál"}
# A runner-up under this share of the two leading candidates' votes made a token contest, recoded unopposed.
TOKEN = 0.05
# --counts prints the unit counts the note quotes. --no-blanket codes Torontál's 1905 county-wide calm line
# as no statement.
STRIP_BLANKET = "--no-blanket" in sys.argv


# Only 1905 was split into acts and charges at reading, so acts are compared on 1905 alone.
def _is_act(row: dict) -> bool:
    return row.get("act_or_charge", "") == "act"


def _blanket(row: dict) -> bool:
    return STRIP_BLANKET and row["paper"] == "Torontál" and row["issue_date"] == "1905-01-26"


def _mh(units: list[dict], *, split: str, key: str) -> float:
    num = den = 0.0
    for y in (1896, 1905):
        a = [u[key] for u in units if u["year"] == y and u[split]]
        b = [u[key] for u in units if u["year"] == y and not u[split]]
        if a and b:
            w = len(a) * len(b) / (len(a) + len(b))
            num, den = num + w * (sum(a) / len(a) - sum(b) / len(b)), den + w
    return num / den


def _cluster_ci(units: list[dict], *, split: str, key: str, rng: random.Random) -> tuple[float, float]:
    by: dict[str, list[dict]] = {}
    for u in units:
        by.setdefault(u["district"], []).append(u)
    names, ds = sorted(by), []
    for _ in range(BOOT):
        sample = [u for n in rng.choices(names, k=len(names)) for u in by[n]]
        if {u[split] for u in sample} == {True, False}:
            ds.append(_mh(sample, split=split, key=key))
    ds.sort()
    return ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds))]


def _units() -> list[dict]:
    rows: dict[tuple[str, int], list[dict]] = {}
    for y in (1896, 1905):
        for r in csv.DictReader((OUT / f"county_{y}.tsv").open(), delimiter="\t"):
            rows.setdefault((r["district"], y), []).append(r)
    nat = {
        r["district"]: 1 - int(r["magyar"]) / int(r["total"])
        for r in csv.DictReader((OUT / "r12_nationality.tsv").open(), delimiter="\t")
    }
    towns, units = _towns(), []
    for r in csv.DictReader((OUT / "r10_contests.tsv").open(), delimiter="\t"):
        y, rs = int(r["year"]), rows[(r["district"], int(r["year"]))]
        cls = {x["class"] for x in rs if not (x["class"] == "calm" and _blanket(x))}
        w, v = r["winner_votes"], r["runner_votes"]
        units.append(
            {
                "year": y,
                "district": r["district"],
                "county": rs[0]["county"],
                "contested": r["contested"],
                "gov": r["gov"] == "yes",
                "state": "incident" if "incident" in cls else "calm" if "calm" in cls else "none",
                "inc": "incident" in cls,
                "act": any(x["class"] == "incident" and _is_act(x) for x in rs),
                "nm": nat[r["district"]] > 0.5,
                "town": r["district"] in towns,
                "votes": bool(w and v),
                "national": bool(w and v) and any(s in r["source"].split("winner and party")[-1] for s in NATIONAL),
                "token": bool(w and v) and int(v) / (int(w) + int(v)) < TOKEN,
                "close": (int(w) - int(v)) / (int(w) + int(v)) <= 0.10 if w and v else None,
            }
        )
    return units


def _newcombe(a: list, *, b: list) -> tuple[float, float]:
    def wilson(k: int, *, n: int) -> tuple[float, float]:
        p, z = k / n, 1.959964
        c, h = (
            (p + z * z / (2 * n)) / (1 + z * z / n),
            z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n),
        )
        return c - h, c + h

    p1, p2 = sum(a) / len(a), sum(b) / len(b)
    (l1, u1), (l2, u2) = wilson(k=sum(a), n=len(a)), wilson(k=sum(b), n=len(b))
    d = p1 - p2
    return d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2)


def _perm(units: list[dict], *, split: str, key: str, strata: str, rng: random.Random) -> float:
    obs, hits = _diff(units, split=split, key=key) or 0, 0
    groups: dict[object, list[dict]] = {}
    for u in units:
        groups.setdefault(u[strata], []).append(u)
    for _ in range(ROUNDS):
        shuffled = []
        for grp in groups.values():
            flags = [u[key] for u in grp]
            rng.shuffle(flags)
            shuffled += [{**u, key: f} for u, f in zip(grp, flags, strict=True)]
        hits += abs(_diff(shuffled, split=split, key=key) or 0) >= abs(obs) - 1e-12
    return hits / ROUNDS


def _ci(units: list[dict], *, split: str, key: str, rng: random.Random) -> tuple[float, float]:
    a, b = [u[key] for u in units if u[split]], [u[key] for u in units if not u[split]]
    ds = sorted(sum(rng.choices(a, k=len(a))) / len(a) - sum(rng.choices(b, k=len(b))) / len(b) for _ in range(BOOT))
    return ds[int(0.025 * BOOT)], ds[int(0.975 * BOOT)]


def _report(name: str, *, units: list[dict], split: str, rng: random.Random) -> None:
    for side, grp in (("yes", [u for u in units if u[split]]), ("no", [u for u in units if not u[split]])):
        c = Counter(u["state"] for u in grp)
        print(f"  {name} {side}: n {len(grp)}, incident {c['incident']}, calm {c['calm']}, none {c['none']}")
    stated = [{**u, "ys": f"{u['year']}"} for u in units if u["state"] != "none"]
    for label, sub, key in (
        ("all units, incident", units, "inc"),
        ("stated only", stated, "inc"),
        ("acts", [u for u in units if str(u["year"]) == "1905"], "act"),
    ):
        d = _diff(sub, split=split, key=key)
        lo, hi = _ci(sub, split=split, key=key, rng=rng)
        py, pc = (
            _perm(sub, split=split, key=key, strata="year", rng=rng),
            _perm(sub, split=split, key=key, strata="county", rng=rng),
        )
        eq = "inside" if -LINE < lo and hi < LINE else "not inside"
        mlo, mhi = _cluster_ci(sub, split=split, key=key, rng=rng)
        nlo, nhi = _newcombe([u[key] for u in sub if u[split]], b=[u[key] for u in sub if not u[split]])
        print(f"  {label}: Newcombe 95% CI {nlo:+.3f} to {nhi:+.3f}")
        print(
            f"  {label}: election-stratified gap {_mh(sub, split=split, key=key):+.3f}, "
            f"district-cluster 95% CI {mlo:+.3f} to {mhi:+.3f}"
        )
        print(
            f"  {label}: gap {d:+.3f}, 95% CI {lo:+.3f} to {hi:+.3f} ({eq} ±{LINE:.2f}), "
            f"p by year {py:.4f}, p by county {pc:.4f}"
        )


def _counts(units: list[dict]) -> None:
    print(f"districts {len({u['district'] for u in units})}, counties {len({u['county'] for u in units})}")
    print(f"stated {sum(u['state'] != 'none' for u in units)} of {len(units)}")
    for y in (1896, 1905):
        con = [u for u in units if u["year"] == y and u["contested"] == "yes"]
        stated, inc, act = (sum(u[k] for u in con) for k in ("stated", "inc", "act"))
        print(f"{y} contested {len(con)}: incident {inc}, act {act}, stated {stated}")
    for r in csv.DictReader((OUT / "r10_contests.tsv").open(), delimiter="\t"):
        w, v = r["winner_votes"], r["runner_votes"]
        if w and v and int(v) / (int(w) + int(v)) < TOKEN:
            print(f"token contest {r['district']} {r['year']}: winner {w}, runner-up {v}")


def main() -> None:
    """Print the post-hoc checks for every frozen comparison."""
    units, rng = _units(), random.Random(SEED)
    if "--counts" in sys.argv:
        _counts([{**u, "stated": u["state"] != "none"} for u in units])
        return
    print(f"units {len(units)}; contested {Counter(u['contested'] for u in units)}")
    print(f"states, all units: {Counter(u['state'] for u in units)}")
    known = [u for u in units if u["contested"] != "unknown"]
    con = [u for u in known if u["contested"] == "yes"]
    print("1. contested vs unopposed")
    _report("contested", units=[{**u, "c": u["contested"] == "yes"} for u in known], split="c", rng=rng)
    print("1b. contest recoded: token contests (runner-up under 5%) as unopposed")
    _report(
        "contested", units=[{**u, "c": u["contested"] == "yes" and not u["token"]} for u in known], split="c", rng=rng
    )
    print("1c. contested only where both counts were printed, in any paper, against unopposed")
    sub = [{**u, "c": u["contested"] == "yes"} for u in known if u["contested"] == "no" or u["votes"]]
    _report("contested", units=sub, split="c", rng=rng)
    print("1d. contested only where a Budapest daily or almanach printed both counts, against unopposed")
    sub = [{**u, "c": u["contested"] == "yes"} for u in known if u["contested"] == "no" or u["national"]]
    _report("contested", units=sub, split="c", rng=rng)
    print("1e. unknown-contest units counted as contested")
    _report("contested", units=[{**u, "c": u["contested"] != "no"} for u in units], split="c", rng=rng)
    print("1f. unknown-contest units counted as unopposed")
    _report("contested", units=[{**u, "c": u["contested"] == "yes"} for u in units], split="c", rng=rng)
    print("token contests:", [(u["district"], u["year"]) for u in known if u["token"]])
    for name, split, sub in (
        ("2. government-won", "gov", con),
        ("3. non-Magyar majority", "nm", con),
        ("4. town seat", "town", con),
        ("5. margin <=10%", "close", [u for u in con if u["close"] is not None]),
    ):
        print(name)
        _report(name.split(". ")[1], units=sub, split=split, rng=rng)
    print("unknown-contest units by state:", Counter(u["state"] for u in units if u["contested"] == "unknown"))
    print("county coverage (stated share) and incident share among stated, contested units:")
    for county in sorted({u["county"] for u in con}):
        g = [u for u in con if u["county"] == county]
        s = [u for u in g if u["state"] != "none"]
        print(f"  {county}: stated {len(s)}/{len(g)}, incident {sum(u['inc'] for u in s)}/{len(s)}")
    print("government-won gap in the first nine counties and in the twelve drawn after (p by election):")
    for name, part in (("first nine", True), ("twelve drawn", False)):
        sub = [u for u in con if (u["county"] in FIRST_NINE) == part]
        print(
            f"  {name}: {len(sub)} units, gap {_diff(sub, split='gov', key='inc'):+.3f}, "
            f"p {_perm(sub, split='gov', key='inc', strata='year', rng=rng):.4f}"
        )
    print(
        "1905 rows in the first nine counties: calm rows of all rows, by the paper's side (government or Liberal first)"
    )
    rows = [r for r in csv.DictReader((OUT / "county_1905.tsv").open(), delimiter="\t") if r["county"] in FIRST_NINE]
    for side, liberal in (("government or Liberal", True), ("other", False)):
        g = [r for r in rows if r["paper_party"].startswith(("Liberal", "government")) == liberal and r["class"]]
        print(f"  {side}: calm {sum(r['class'] == 'calm' for r in g)}/{len(g)}")


if __name__ == "__main__":
    main()
