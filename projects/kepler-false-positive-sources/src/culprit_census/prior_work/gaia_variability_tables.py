"""Check whether Gaia DR4's variability tables put an eclipse on each KOI's period on its culprit or on its host.
`fetch` maps the culprits' and hosts' DR3 ids to DR4 and reads their eclipsing-binary and planetary-transit rows into
`dl/gaia_dr4/`; `score` applies the rule frozen in probe.md and prints tallies, a shuffled-period null and each match.
Usage: gaia_variability_tables.py fetch|score CATALOGUE
"""

import csv
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
STORE = Path("dl/gaia_dr4")
FLAGS = ("flag_leak", "flag_off_ephemeris", "flag_contradicted")
RATIOS = (0.5, 1.0, 2.0)
TOL = 0.01
PERMUTATIONS = 10_000


def _tap(*, query: str, out: Path) -> None:
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode()
    with urllib.request.urlopen(urllib.request.Request(TAP, data=data), timeout=600) as resp:
        out.write_bytes(resp.read())


def _hosts() -> dict[str, str]:
    hosts = {}
    with open("out/census_all.jsonl") as fh:
        for line in fh:
            if '"dist": 0.0' in line:
                koi = line.split('"koi": "')[1].split('"')[0]
                hosts[koi] = line.split('"dist": 0.0')[0].rsplit('"gaia": "Gaia DR3 ', 1)[1].split('"')[0]
    return hosts


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def fetch(*, rows: list[dict[str, str]]) -> None:
    """Write the DR3-to-DR4 map and both variability tables' rows for every culprit and host."""
    STORE.mkdir(parents=True, exist_ok=True)
    hosts = _hosts()
    ids = sorted({r["gaia_dr3"] for r in rows} | {hosts[r["koi"]] for r in rows if r["koi"] in hosts})
    _tap(
        query="SELECT source_id, dr3_source_id, angular_distance, probable_match FROM gaiadr4.dr3_neighbourhood "
        f"WHERE dr3_source_id IN ({','.join(ids)})",
        out=STORE / "neighbourhood.csv",
    )
    dr4 = sorted({m["source_id"] for m in _read(STORE / "neighbourhood.csv")})
    _tap(
        query=f"SELECT source_id, frequency FROM gaiadr4.vari_eclipsing_binary WHERE source_id IN ({','.join(dr4)})",
        out=STORE / "eclipsing_binary.csv",
    )
    _tap(
        query="SELECT source_id, transit_period FROM gaiadr4.vari_planetary_transit "
        f"WHERE source_id IN ({','.join(dr4)})",
        out=STORE / "planetary_transit.csv",
    )
    print(f"✅ {len(ids)} DR3 ids, {len(dr4)} DR4 ids")


def _dr4_map() -> dict[str, str]:
    best: dict[str, tuple[bool, float, str]] = {}
    for m in _read(STORE / "neighbourhood.csv"):
        key = (m["probable_match"].lower() == "true", -float(m["angular_distance"] or "inf"), m["source_id"])
        if m["dr3_source_id"] not in best or key > best[m["dr3_source_id"]]:
            best[m["dr3_source_id"]] = key
    return {dr3: key[2] for dr3, key in best.items()}


def _periods() -> dict[str, list[float]]:
    periods: dict[str, list[float]] = {}
    for r in _read(STORE / "eclipsing_binary.csv"):
        if r["frequency"]:
            periods.setdefault(r["source_id"], []).append(1 / float(r["frequency"]))
    for r in _read(STORE / "planetary_transit.csv"):
        if r["transit_period"]:
            periods.setdefault(r["source_id"], []).append(float(r["transit_period"]))
    return periods


def _on(*, gaia: list[float], koi: float) -> bool:
    return any(abs(p / (k * koi) - 1) <= TOL for p in gaia for k in RATIOS)


def score(*, rows: list[dict[str, str]]) -> None:
    """Print, per group, mapped stars, culprit and host matches against the shuffled-period null, then each match."""
    hosts, dr4, periods = _hosts(), _dr4_map(), _periods()
    groups = (("catalogue", rows), ("unflagged", [r for r in rows if all(r[f] in ("", "0") for f in FLAGS)]))
    for name, group in groups:
        cul = [periods.get(dr4.get(r["gaia_dr3"], ""), []) for r in group]
        hst = [periods.get(dr4.get(hosts.get(r["koi"], ""), ""), []) for r in group]
        kp = [float(r["period_d"]) for r in group]
        c_hit = [_on(gaia=g, koi=p) for g, p in zip(cul, kp, strict=True)]
        h_hit = [_on(gaia=g, koi=p) for g, p in zip(hst, kp, strict=True)]
        rng = random.Random(0)
        null = []
        for _ in range(PERMUTATIONS):
            shuffled = rng.sample(kp, len(kp))
            null.append(sum(_on(gaia=g, koi=p) for g, p in zip(cul, shuffled, strict=True)))
        null.sort()
        n_c, n_h = sum(c_hit), sum(h_hit)
        p99 = null[int(0.99 * PERMUTATIONS)]
        verdict = "pass" if n_c > p99 and n_h < n_c else "contradicted" if n_h >= n_c > p99 else "fail"
        print(
            f"{name}: {len(group)} KOIs; culprits mapped {sum(r['gaia_dr3'] in dr4 for r in group)}, "
            f"with a Gaia period {sum(bool(g) for g in cul)}; hosts with a Gaia period {sum(bool(g) for g in hst)}"
        )
        print(
            f"  culprit matches {n_c}, host matches {n_h}, both {sum(a and b for a, b in zip(c_hit, h_hit, strict=True))}"
            f"; null mean {sum(null) / PERMUTATIONS:.2f}, 99th percentile {p99}; {verdict}"
        )
    for r in rows:
        c = periods.get(dr4.get(r["gaia_dr3"], ""), [])
        h = periods.get(dr4.get(hosts.get(r["koi"], ""), ""), [])
        kp = float(r["period_d"])
        if _on(gaia=c, koi=kp) or _on(gaia=h, koi=kp):
            print(f"  {r['koi']} P={kp:.5f} culprit {[round(p, 5) for p in c]} host {[round(p, 5) for p in h]}")


def main() -> None:
    """Run the named step on the catalogue."""
    rows = _read(Path(sys.argv[2]))
    {"fetch": fetch, "score": score}[sys.argv[1]](rows=rows)


if __name__ == "__main__":
    main()
