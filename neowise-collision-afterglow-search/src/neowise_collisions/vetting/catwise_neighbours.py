"""The neighbour check fixed in probe.md on 2026-11-13, before any survivor is opened: CatWISE2020 sources within 8"
of each survivor's Gaia DR3 (J2016.0) position, and whether one other than the target is bright enough in W2 to fake
the dip. Writes one TSV row per survivor and prints the counts.
Usage: catwise_neighbours.py VET_LOG PARENT_CSV OUT_TSV [TABLE NO_TARGET_TSV]: AllWISE redoes CatWISE's no-target rows
"""

import csv
import math
import sys
import time

import httpx

TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
RADIUS_AS = 8.0  # about WISE's W2 beam (6.4") plus the scan-direction shift
TARGET_AS = 3.0  # the target is the nearest CatWISE source within this
DW2_MAX = 1.5  # a neighbour no more than this much fainter in W2 (a quarter of the flux) explains a 0.2 mag dip


def _sep_as(ra1: float, *, dec1: float, ra2: float, dec2: float) -> float:
    d = math.radians
    c = math.sin(d(dec1)) * math.sin(d(dec2)) + math.cos(d(dec1)) * math.cos(d(dec2)) * math.cos(d(ra1 - ra2))
    return math.degrees(math.acos(min(1.0, c))) * 3600


def _cone(client: httpx.Client, *, ra: float, dec: float, table: str) -> list[dict]:
    q = (
        f"SELECT ra, dec, w2mpro FROM {table} WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra}, {dec}, {RADIUS_AS / 3600})) = 1"
    )
    for attempt in range(3):
        try:
            r = client.get(TAP, params={"QUERY": q, "FORMAT": "csv"})
            r.raise_for_status()
            return list(csv.DictReader(r.text.splitlines()))
        except httpx.HTTPError:
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"IRSA cone failed at {ra} {dec}")


def main() -> None:
    """Classify each survivor as neighbour-explained, no-target or review."""
    vet, parent, out = sys.argv[1:4]
    kept = {ln.split(":")[0] for ln in open(vet) if ln.rstrip().endswith("-> kept")}
    table = sys.argv[4] if len(sys.argv) > 4 else "catwise_2020"
    if len(sys.argv) > 5:
        kept &= {
            r["source_id"] for r in csv.DictReader(open(sys.argv[5]), delimiter="\t") if r["verdict"] == "no-target"
        }
    pos = {
        r["source_id"]: (float(r["ra"]), float(r["dec"]))
        for r in csv.DictReader(open(parent))
        if r["source_id"] in kept
    }
    rows = []
    with httpx.Client(timeout=120) as client:
        for sid in sorted(kept):
            ra, dec = pos[sid]
            src = [
                s | {"sep": _sep_as(ra, dec1=dec, ra2=float(s["ra"]), dec2=float(s["dec"]))}
                for s in _cone(client, ra=ra, dec=dec, table=table)
            ]
            src = [s for s in src if s["w2mpro"] not in ("", None)]
            src.sort(key=lambda s: s["sep"])
            target = src[0] if src and src[0]["sep"] <= TARGET_AS else None
            if target is None:
                rows.append({"source_id": sid, "n8": len(src), "verdict": "no-target"})
                continue
            tw2 = float(target["w2mpro"])
            bright = [s for s in src[1:] if float(s["w2mpro"]) <= tw2 + DW2_MAX]
            near = bright[0] if bright else None
            rows.append({"source_id": sid, "n8": len(src), "target_sep": f"{target['sep']:.2f}", "target_w2": tw2,
                         "bright_neighbours": len(bright), "nearest_sep": f"{near['sep']:.2f}" if near else "",
                         "nearest_dw2": f"{float(near['w2mpro']) - tw2:.2f}" if near else "",
                         "verdict": "neighbour" if bright else "review"})  # fmt: skip
            time.sleep(0.5)
    cols = ["source_id", "n8", "target_sep", "target_w2", "bright_neighbours", "nearest_sep", "nearest_dw2", "verdict"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("neighbour", "review", "no-target")}
    print(f"survivors {len(rows)}: {counts}")


if __name__ == "__main__":
    main()
