"""Fetch ERA5 six-hourly 850 hPa wind over the North Sea into dl/era5_uv850_FIRST[-LAST].nc, newest years first.
Adopts this account's queued or finished jobs for the same request before submitting, so a restart never duplicates.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.sources.reanalysis_wind FIRST LAST
(years already on disk are kept)"""

import os
import sys
import time
from pathlib import Path

import requests

API = "https://cds.climate.copernicus.eu/api/retrieve/v1"
DATASET = "reanalysis-era5-pressure-levels"
AREA = [62, -6, 49, 13]  # N, W, S, E: the North Sea and its coasts from Brittany's latitude to Norway
VARS = ["u_component_of_wind", "v_component_of_wind"]
DL = Path("dl")
POLL_S = 120
BEAT_S = 1800  # under runs.py's stall window, so a run waiting in the CDS queue never reads as stalled
CHUNK = 3  # years per request: CDS's size limit is 60,000 and one year here costs 17,520 (2026-11-30)


def _request(years: tuple[int, ...]) -> dict:
    return {"product_type": ["reanalysis"], "variable": VARS, "year": [str(y) for y in years],
            "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
            "pressure_level": ["850"], "time": ["00:00", "06:00", "12:00", "18:00"],
            "data_format": "netcdf", "area": AREA}  # fmt: skip


def _have() -> set[int]:
    spans = [f.stem.removeprefix("era5_uv850_").split("-") for f in DL.glob("era5_uv850_*.nc")]
    return {y for span in spans for y in range(int(span[0]), int(span[-1]) + 1)}


def _jobs(s: requests.Session, *, known: dict[str, tuple[int, ...] | None]) -> dict[tuple[int, ...], tuple[str, str]]:
    rank = {"successful": 0, "running": 1, "accepted": 2}
    out: dict[tuple[int, ...], tuple[str, str]] = {}
    for status in rank:
        body = s.get(f"{API}/jobs", params={"status": status, "limit": 100}, timeout=60).json()
        if "jobs" not in body:  # CDS sometimes answers with an error document instead of the list
            raise ValueError(str(body)[:200])
        for j in body["jobs"]:
            jid = j["jobID"]
            if jid not in known:
                ids = s.get(f"{API}/jobs/{jid}", params={"request": "true"}, timeout=60).json()
                r = ids.get("metadata", {}).get("request", {}).get("ids", {})
                ok = ids.get("processID") == DATASET and r.get("area") == AREA and r.get("variable") == VARS
                years = [r["year"]] if isinstance(r.get("year"), str) else r.get("year", [])  # one value comes unlisted
                known[jid] = tuple(sorted(int(y) for y in years)) if ok and 0 < len(years) <= CHUNK else None
            year = known[jid]
            if year is not None and (year not in out or rank[status] < rank[out[year][1]]):
                out[year] = (jid, status)
    return out


def main(first: int, last: int) -> None:
    """Fetch ERA5 850 hPa wind for each year from first to last, newest first."""
    s = requests.Session()
    s.headers["PRIVATE-TOKEN"] = os.environ["CDS_API_KEY"]
    known: dict[str, tuple[int, ...] | None] = {}
    pending, full_at, beat = None, None, 0.0
    while missing := sorted(set(range(first, last + 1)) - _have(), reverse=True):
        try:
            jobs = _jobs(s, known=known)
        except (requests.RequestException, ValueError) as err:  # CDS gateway errors return HTML, not JSON
            print(f"⚠️ job list failed, retrying: {str(err)[:120]}", flush=True)
            time.sleep(POLL_S)
            continue
        for years, (jid, status) in jobs.items():
            if status != "successful" or not set(years) & set(missing):
                continue
            res = s.get(f"{API}/jobs/{jid}/results", timeout=60)
            if res.status_code != 200:
                known[jid] = None  # expired results; resubmit next round
                continue
            out = DL / f"era5_uv850_{'-'.join(str(y) for y in sorted({years[0], years[-1]}))}.nc"
            tmp = out.with_suffix(".part")
            with s.get(res.json()["asset"]["value"]["href"], stream=True, timeout=600) as r:
                r.raise_for_status()
                tmp.write_bytes(r.content)
            tmp.rename(out)
            print(f"✅ {out} {out.stat().st_size / 1e6:.1f} MB", flush=True)
        asked = {y for years in jobs for y in years}
        live = sum(status != "successful" for _, status in jobs.values())
        if time.time() - beat > BEAT_S:
            beat = time.time()
            queued = ", ".join(f"{y[0]}-{y[-1]} {st}" for y, (_, st) in sorted(jobs.items()) if st != "successful")
            print(f"⏳ {len(missing)} years missing; CDS: {queued or 'nothing queued'}", flush=True)
        if pending and pending not in {jid for jid, _ in jobs.values()}:
            full_at, pending = live, None  # CDS rejected it past its per-dataset queue cap; wait for a slot
            print(f"⏳ queue full at {live} jobs", flush=True)
        elif full_at is not None and live < full_at:
            full_at = None
        if (free := [y for y in missing if y not in asked]) and full_at is None:
            chunk = [free[0]]
            for y in free[1:]:
                if y == chunk[-1] - 1 and len(chunk) < CHUNK:
                    chunk.append(y)
            years = tuple(sorted(chunk))
            # One submission per round: CDS may reject an accepted job later, past its per-dataset queue limit.
            r = s.post(f"{API}/processes/{DATASET}/execution", json={"inputs": _request(years)}, timeout=60)
            if r.ok:
                pending = r.json()["jobID"]
                known[pending] = years
                print(f"submitted {years}", flush=True)
            elif "queued requests" not in r.text and r.status_code < 500:
                raise SystemExit(f"{years}: {r.status_code} {r.text[:300]}")
        time.sleep(POLL_S)


if __name__ == "__main__":
    main(first=int(sys.argv[1]), last=int(sys.argv[2]))
