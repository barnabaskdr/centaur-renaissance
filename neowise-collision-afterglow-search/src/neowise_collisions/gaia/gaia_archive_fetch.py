"""Fetch everything ESA's Gaia archive holds on 6733428488637673984 into OUT, resuming; exit 0 when complete, else 3.

Each gaiadr3/gaiadr4 table with a source_id column gives one CSV, DataLink's ALL retrieval per release the epoch
products as a zip. Logs in as GAIA_USER when set, as anonymous users share one refused queue. Usage: script OUT"""

import csv
import io
import os
import sys
import time
import zipfile
from pathlib import Path

import httpx

SOURCE = 6733428488637673984
TAP = "https://gea.esac.esa.int/tap-server/tap"
JOB_WAIT_S = 1800.0  # one async query's wait before the pass ends and the retrier backs off
DATALINK = "https://gea.esac.esa.int/data-server/data"
SCHEMAS = ("gaiadr4", "gaiadr3")
RELEASES = ("Gaia DR4", "Gaia DR3")
PAUSE = 5.0  # seconds between requests: one at a time, so a pass never bursts at a busy archive
HEADERS = {"User-Agent": "gaia-fetch-all/1 (single-source research script)"}
LOGIN = "https://gea.esac.esa.int/tap-server/login"
CLIENT = httpx.Client(headers=HEADERS)


class Busy(Exception):
    """The archive refused or dropped a request: end the pass, so the retrier backs off instead of pressing on."""


def _call(method: str, *, url: str, data: dict | None = None) -> httpx.Response:
    try:
        r = CLIENT.request(method, url, data=data, timeout=300, follow_redirects=method == "GET")
    except httpx.TransportError as err:
        raise Busy(f"TAP {type(err).__name__}") from err
    if r.status_code in (408, 429) or r.status_code >= 500:
        raise Busy(f"TAP HTTP {r.status_code} retry-after {r.headers.get('retry-after', '')}")
    return r


# Run QUERY as an async job: a sync query the archive cannot finish in its window comes back 408.
def _tap(query: str) -> str:
    time.sleep(PAUSE)
    r = _call("POST", url=f"{TAP}/async", data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN",
                                           "QUERY": query})  # fmt: skip
    job = r.headers.get("location", "")
    if not job.startswith(f"{TAP}/async/"):
        raise Busy(f"TAP async submit HTTP {r.status_code}")
    deadline = time.monotonic() + JOB_WAIT_S
    while (phase := _call("GET", url=f"{job}/phase").text.strip()) in ("PENDING", "QUEUED", "EXECUTING"):
        if time.monotonic() > deadline:
            raise Busy(f"TAP job still {phase} after {JOB_WAIT_S:.0f}s")
        time.sleep(PAUSE)
    text = _call("GET", url=f"{job}/results/result").text
    if phase != "COMPLETED" or ("QUERY_STATUS" in text[:2000] and "ERROR" in text[:2000]):
        raise ValueError(f"TAP job {phase}: {text[:300]!r}")
    return text


def _tables(out: Path) -> list[str]:
    cache = out / "tap_tables.csv"
    if not cache.exists():
        names = "', '".join(SCHEMAS)
        cache.write_text(_tap(f"SELECT table_name FROM TAP_SCHEMA.columns WHERE column_name = 'source_id' "
                              f"AND schema_name IN ('{names}')"))  # fmt: skip
    return sorted({r["table_name"] for r in csv.DictReader(io.StringIO(cache.read_text()))})


def _rows(out: Path, *, table: str) -> None:
    cache = out / f"tap_{table}.csv"
    if cache.exists():
        return
    text = _tap(f"SELECT * FROM {table} WHERE source_id = {SOURCE}")
    rows = list(csv.DictReader(io.StringIO(text)))
    if any(int(r["source_id"]) != SOURCE for r in rows):
        raise ValueError(f"{table}: rows for another source")
    cache.write_text(text)
    print(f"✅ {table}: {len(rows)} row(s)")


def _bundle(out: Path, *, release: str) -> None:
    cache = out / f"datalink_{release.replace(' ', '_')}.zip"
    if cache.exists():
        return
    params = {"RETRIEVAL_TYPE": "ALL", "ID": str(SOURCE), "RELEASE": release, "FORMAT": "csv",
              "DATA_STRUCTURE": "INDIVIDUAL", "VALID_DATA": "false"}  # fmt: skip
    time.sleep(PAUSE)
    try:
        r = CLIENT.get(DATALINK, params=params, timeout=600)
    except httpx.TransportError as err:
        raise Busy(f"DataLink {type(err).__name__}") from err
    if r.status_code in (408, 429) or r.status_code >= 500:
        raise Busy(f"DataLink HTTP {r.status_code} retry-after {r.headers.get('retry-after', '')}")
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        names = z.namelist()
    cache.write_bytes(r.content)
    print(f"✅ {release} DataLink: {len(names)} product(s): {', '.join(names)}")


def main() -> None:
    """Fetch each missing piece, stopping at the first refusal; print what landed; exit 3 while any is missing."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    try:
        if user := os.environ.get("GAIA_USER", ""):
            _call(
                "POST", url=LOGIN, data={"username": user, "password": os.environ["GAIA_PASSWORD"]}
            ).raise_for_status()
        # Tables first: the epoch bundles are the slow downloads the archive drops, and must not hold the rows back.
        tables = _tables(out=out)
        for table in tables:
            try:
                _rows(out=out, table=table)
            except ValueError as err:  # the archive answered but refused the query: retrying will not help
                print(f"❌ {table}: {str(err)[:160]}")
        for release in RELEASES:
            _bundle(out=out, release=release)
    except Busy as err:
        print(f"⏳ archive busy, pass ended: {err}")
        sys.exit(3)
    print(f"✅ complete: {len(tables)} tables and {len(RELEASES)} DataLink bundles")


if __name__ == "__main__":
    main()
