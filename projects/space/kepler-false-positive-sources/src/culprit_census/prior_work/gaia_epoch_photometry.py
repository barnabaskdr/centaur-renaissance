"""Read chosen stars' DR4 epoch photometry from the CDN's bulk Parquet by page (copied from the dip probe).

The 33,469 files are sorted by source_id and carry page indexes, so each star costs one 20,000-row page per column
plus its row group's source_id dictionary. Usage: gaia_epoch_photometry.py index OUT | fetch OUT IDS.parquet [colour]
"""

import struct
import sys
import time
from compression import zstd
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from culprit_census.prior_work.thrift_compact import read_struct

ROOT = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/"
COLS = ["source_id", "g_obs_time", "g_mag", "g_flux", "g_flux_error"]
COLOUR = ["source_id", "g_obs_time", "g_mag", "bp_obs_time", "bp_mag", "rp_obs_time", "rp_mag"]
NUMPY = {1: "<i4", 2: "<i8", 4: "<f4", 5: "<f8"}  # Parquet physical type → dtype
WORKERS = 64
FETCH = ThreadPoolExecutor(512)  # leaf ranged reads; a row group's ~30 sequential reads made the fetch latency-bound
TAIL = 65536


def _get(http: httpx.Client, url: str, start: int, stop: int) -> bytes:
    for attempt in range(6):
        try:
            r = http.get(url, headers={"Range": f"bytes={start}-{stop - 1}"})
            if r.status_code == 206:
                return r.content
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except httpx.TransportError:
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"gave up on {url} bytes {start}-{stop}")


def _int(raw: bytes) -> int:
    return int.from_bytes(raw, "little", signed=True)


def _footer(http: httpx.Client, path: str, size: int) -> list[dict]:
    url = ROOT + path
    tail = _get(http, url, size - TAIL, size)
    n = struct.unpack("<i", tail[-8:-4])[0]
    raw = tail[-8 - n : -8] if n + 8 <= TAIL else _get(http, url, size - 8 - n, size - 8)
    meta, _ = read_struct(raw)
    leaves = [e for e in meta[2] if 5 not in e]  # schema elements without children
    optional = {e[4].decode(): e.get(3) == 1 for e in leaves}
    out = []
    for g, rg in enumerate(meta[4]):
        row = {"path": path, "rg": g, "rows": rg[3]}
        for chunk in rg[1]:
            md = chunk[3]
            name = b".".join(md[3]).decode()
            if name not in optional:  # nested per-CCD flag lists, never read
                continue
            stats = md.get(12, {})
            if name == "source_id":
                row["sid_min"], row["sid_max"] = _int(stats.get(6, stats.get(2))), _int(stats.get(5, stats.get(1)))
                row["sid_ci"], row["sid_ci_len"] = chunk[6], chunk[7]
            row[f"{name}:type"], row[f"{name}:opt"] = md[1], optional[name]
            row[f"{name}:dict"] = md.get(11, -1)
            row[f"{name}:data"] = md[9]
            row[f"{name}:oi"], row[f"{name}:oi_len"] = chunk[4], chunk[5]
        out.append(row)
    return out


def _rle(b: bytes, *, i: int, width: int, count: int) -> np.ndarray:
    out, got, nbytes = np.empty(count, dtype=np.int64), 0, (width + 7) // 8
    while got < count:
        head, shift = 0, 0
        while True:
            x = b[i]
            i += 1
            head |= (x & 0x7F) << shift
            shift += 7
            if not x & 0x80:
                break
        if head & 1:
            n = (head >> 1) * 8
            bits = np.unpackbits(np.frombuffer(b, np.uint8, n * width // 8, i), bitorder="little")
            vals = (bits.reshape(n, width) << np.arange(width)).sum(axis=1) if width else np.zeros(n, np.int64)
            i += n * width // 8
        else:
            n = head >> 1
            vals = np.full(n, int.from_bytes(b[i : i + nbytes], "little"))
            i += nbytes
        take = min(n, count - got)
        out[got : got + take] = vals[:take]
        got += take
    return out


def _page(raw: bytes) -> tuple[dict, bytes]:
    head, k = read_struct(raw)
    return head, zstd.decompress(raw[k : k + head[3]])


def _column(
    http: httpx.Client, *, url: str, col: str, rg: dict, loc: dict, dictionary: np.ndarray | None
) -> np.ndarray:
    head, body = _page(_get(http, url, loc[1], loc[1] + loc[2]))
    rows, enc = head[5][1], head[5][2]
    defined = np.ones(rows, bool)
    if rg[f"{col}:opt"]:
        n = struct.unpack_from("<i", body, 0)[0]
        defined = _rle(body, i=4, width=1, count=rows).astype(bool)
        body = body[4 + n :]
    nvals = int(defined.sum())
    if enc in (2, 8):
        if dictionary is None:
            raise ValueError(f"{col}: dictionary-encoded page without a dictionary page")
        vals = dictionary[_rle(body, i=1, width=body[0], count=nvals)] if nvals else np.empty(0, dictionary.dtype)
    elif enc == 0:
        vals = np.frombuffer(body, NUMPY[rg[f"{col}:type"]], nvals)
    else:
        raise ValueError(f"{col}: encoding {enc} not handled")
    out = np.full(rows, np.nan if vals.dtype.kind == "f" else -1, dtype=vals.dtype)
    out[defined] = vals
    return out


def _dictionary(http: httpx.Client, *, url: str, rg: dict, col: str) -> np.ndarray | None:
    if rg[f"{col}:dict"] < 0:
        return None
    start = rg[f"{col}:dict"]
    raw = _get(http, url, start, rg[f"{col}:data"])
    head, body = _page(raw)
    return np.frombuffer(body, NUMPY[rg[f"{col}:type"]], head[7][1])


def _group(http: httpx.Client, rg: dict, want: np.ndarray, cols: list[str]) -> pa.Table:
    url = ROOT + rg["path"]
    oi0 = min(rg[f"{c}:oi"] for c in cols)
    ci_raw, oi_raw = FETCH.map(lambda a: _get(http, url, *a), [
        (rg["sid_ci"], rg["sid_ci"] + rg["sid_ci_len"]),
        (oi0, max(rg[f"{c}:oi"] + rg[f"{c}:oi_len"] for c in cols)),
    ])  # fmt: skip
    ci, _ = read_struct(ci_raw)
    lo, hi = np.array([_int(x) for x in ci[2]]), np.array([_int(x) for x in ci[3]])
    pages = sorted({p for s in want for p in np.flatnonzero((lo <= s) & (hi >= s))})
    index = {c: read_struct(oi_raw[rg[f"{c}:oi"] - oi0 :])[0][1] for c in cols}
    first = [loc[3] for loc in index["source_id"]]
    if any([loc[3] for loc in index[c]] != first for c in cols):
        raise ValueError(f"{url} rg {rg['rg']}: columns' pages do not share row boundaries")
    dicts = dict(zip(cols, FETCH.map(lambda c: _dictionary(http, url=url, rg=rg, col=c), cols), strict=True))
    cells = [(p, c) for p in pages for c in cols]

    def _cell(pc: tuple[int, str]) -> np.ndarray:
        return _column(http, url=url, col=pc[1], rg=rg, loc=index[pc[1]][pc[0]], dictionary=dicts[pc[1]])

    got = dict(zip(cells, FETCH.map(_cell, cells), strict=True))
    parts = []
    for p in pages:
        rows = np.isin(got[p, "source_id"], want)
        if rows.any():
            parts.append(pa.table({c: got[p, c][rows] for c in cols}))
    return pa.concat_tables(parts) if parts else pa.table({})


def _client() -> httpx.Client:
    return httpx.Client(timeout=120, follow_redirects=True, headers={"User-Agent": "centaur-renaissance-research"},
                        limits=httpx.Limits(max_connections=512))  # fmt: skip


def index(out: Path) -> None:
    """Read every file's footer into OUT/index.parquet: row groups' source_id ranges and page-index positions."""
    http = _client()
    lines = http.get(ROOT + "_data_file_sizes.txt").raise_for_status().text.splitlines()
    files = [(p.removeprefix("./"), int(s)) for p, s in (ln.split("\t") for ln in lines)]
    t0, rows = time.time(), []
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, part in enumerate(ex.map(lambda f: _footer(http, *f), files), 1):
            rows += part
            if i % 1000 == 0:
                print(f"  {i}/{len(files)} footers, {time.time() - t0:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out / "index.parquet")
    print(f"index: {len(files)} files, {len(rows)} row groups in {time.time() - t0:.0f} s")


def fetch(out: Path, ids_path: Path, cols: list[str], name: str) -> None:
    """Write OUT/NAME: every transit of the source_ids in IDS.parquet, rejected ones included."""
    groups = pq.read_table(out / "index.parquet").to_pylist()
    ids = np.unique(pq.read_table(ids_path, columns=["source_id"])["source_id"].to_numpy())
    jobs = []
    for rg in groups:
        want = ids[(ids >= rg["sid_min"]) & (ids <= rg["sid_max"])]
        if len(want):
            jobs.append((rg, want))
    http, t0, parts, done = _client(), time.time(), [], 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, tb in enumerate(ex.map(lambda j: _group(http, *j, cols=cols), jobs), 1):
            if tb.num_rows:
                parts.append(tb)
                done += len(np.unique(tb["source_id"].to_numpy()))
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} row groups, {done} stars, {time.time() - t0:.0f} s", flush=True)
    table = pa.concat_tables(parts)
    pq.write_table(table, out / name)
    found = len(np.unique(table["source_id"].to_numpy()))
    print(f"epochs: {len(ids)} stars asked, {found} found, {table.num_rows:,} transits, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["index", out]:
            index(Path(out))
        case ["fetch", out, ids]:
            fetch(Path(out), Path(ids), cols=COLS, name="epochs.parquet")
        case ["fetch", out, ids, "colour"]:
            fetch(Path(out), Path(ids), cols=COLOUR, name="epochs_colour.parquet")
        case _:
            sys.exit(__doc__)
