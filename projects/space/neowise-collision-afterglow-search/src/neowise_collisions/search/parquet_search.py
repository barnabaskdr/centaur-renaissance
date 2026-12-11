"""Run the frozen G < 14 search on NEOWISE's public Parquet, false_positive_run.py's rule unchanged.

Stars are read per HEALPix k5 pixel their 3 arcsec disc touches; a stopped pixel resumes. Stages (run_on_host.sh):
index, pending, pixels P..., finish, which must match every finished fp/ batch exactly."""

import csv
import json
import os
import shutil
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq

ROOT = "nasa-irsa-wise/wise/neowiser/catalogs/p1bs_psd/healpix_k5"
YEARS = [f"year{y}" for y in range(1, 12)] + ["addendum"]
COLS = "ra dec mjd w1mpro w1sigmpro w2mpro w2sigmpro qual_frame cc_flags nb na qi_fact saa_sep moon_masked".split()
RADIUS_DEG = 0.000833333
DMAGS = (0.1, 0.2, 0.3, 0.5)
BATCH_ROWS = 200_000  # both sizes keep two workers inside the science slice's 1 GB
STARS_PER_SHARD = 40
PIECE = 8 << 20  # bytes a fetch thread holds: whole column chunks across AHEAD threads overran the 1 GB slice
AHEAD = 8  # year files fetched at once: a pixel took 74 s on h1 read in place, 38 s at 4, 31 s at 8, 29 s at 11
# IRSA's TAP prints these columns at fixed decimals; Parquet holds doubles a bit off them (12.443000000000001), which
# flipped three of 329,673 stars at an exact dmag tie, so the rule reads the numbers as IRSA prints them.
IRSA_DECIMALS = {"ra": 7, "dec": 7, "mjd": 8, "w1mpro": 3, "w1sigmpro": 3, "w2mpro": 3, "w2sigmpro": 3, "saa_sep": 3}

pa.set_memory_pool(pa.system_memory_pool())  # the bundled pools keep freed buffers
pa.set_cpu_count(1)
pa.set_io_thread_count(2)

source = (Path(__file__).parent / "false_positive_run.py").read_text()
rule: dict = {}
exec(
    source[: source.index("def batch(")], rule
)  # the frozen rule itself, without false_positive_run.py's run at import
ok, visits, flag = rule["ok"], rule["visits"], rule["flag"]


def index(root: Path, idx: Path) -> None:
    """Write one star array per pixel, with a touches-another-pixel mark; 5 million dicts would not fit the slice."""
    sids, ras, decs = [], [], []
    for path in sorted((root / "chunks").glob("c*.csv")):
        with open(path) as fh:
            rows = list(csv.DictReader(fh))
        sids.append(np.array([int(r["source_id"]) for r in rows], dtype=np.int64))
        ras.append(np.array([float(r["ra"]) for r in rows]))
        decs.append(np.array([float(r["dec"]) for r in rows]))
    sid, ra, dec = np.concatenate(sids), np.concatenate(ras), np.concatenate(decs)
    centre = hp.ang2pix(32, ra, dec, nest=True, lonlat=True)
    cosd = np.maximum(np.cos(np.radians(dec)), 1e-6)
    touch = [centre]
    for angle in np.arange(0, 2 * np.pi, np.pi / 4):
        r, d = ra + RADIUS_DEG * np.cos(angle) / cosd, np.clip(dec + RADIUS_DEG * np.sin(angle), -90, 90)
        touch.append(hp.ang2pix(32, r % 360, d, nest=True, lonlat=True))
    pixels = np.stack(touch, axis=1)
    edge = (pixels != centre[:, None]).any(axis=1)
    members: dict = {}
    for i in np.flatnonzero(edge):
        for p in set(pixels[i].tolist()):
            members.setdefault(p, []).append(i)
    order = np.argsort(centre, kind="stable")
    cuts = np.searchsorted(centre[order], np.arange(12 * 32**2 + 1))
    for p in range(12 * 32**2):
        inner = order[cuts[p] : cuts[p + 1]]
        keep = np.unique(np.concatenate([inner[~edge[inner]], np.array(members.get(p, []), dtype=np.int64)]))
        if len(keep):
            np.savez(idx / f"p{p:05d}.npz", sid=sid[keep], ra=ra[keep], dec=dec[keep], edge=edge[keep])


def files_of(fs: pafs.S3FileSystem, *, pixel: int) -> list[str]:
    """A pixel's parquet files across the years; the addendum lacks most pixels, so folders are listed, not assumed."""
    found = []
    for year in YEARS:
        base = f"{ROOT}/{year}/neowiser-healpix_k5-{year}.parquet/healpix_k0={pixel // 1024}/healpix_k5={pixel}"
        infos = fs.get_file_info(pafs.FileSelector(base, allow_not_found=True))
        found += [i.path for i in infos if i.path.endswith(".parquet")]
    return found


def slim(fs: pafs.S3FileSystem, path: str, dest: Path) -> Path:
    """Copy COLS' column chunks and the footer to a sparse local file at their offsets, readable as the file."""
    with fs.open_input_file(path) as fh:
        size = fh.size()
        md = pq.ParquetFile(fh).metadata
        footer = int.from_bytes(fh.read_at(8, size - 8)[:4], "little") + 8
        spans = [(size - footer, footer)]
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            for j in range(rg.num_columns):
                c = rg.column(j)
                if c.path_in_schema in COLS:
                    start = min(o for o in (c.dictionary_page_offset, c.data_page_offset) if o)
                    spans.append((start, c.total_compressed_size))
        part = dest.with_suffix(".part")
        with open(part, "wb") as out:
            out.truncate(size)
            for start, length in spans:
                out.seek(start)
                for at in range(start, start + length, PIECE):
                    out.write(fh.read_at(min(PIECE, start + length - at), at))
    part.replace(dest)
    return dest


def read_pixel(pixel: int, *, stars: dict, spool: Path) -> None:
    """Spool rows within 3 arcsec of each star to one Arrow stream per star group: a polar pixel's rows need 3 GB."""
    fs = pafs.S3FileSystem(anonymous=True, region="us-west-2", connect_timeout=30, request_timeout=120)
    by_dec = np.argsort(stars["dec"])
    ra0, dec0 = np.radians(stars["ra"][by_dec]), np.radians(stars["dec"][by_dec])
    sid = stars["sid"][by_dec]
    shard_of = shards(stars["sid"])[by_dec]
    schema = None
    todo = [(i, p) for i, p in enumerate(sorted(files_of(fs, pixel=pixel))) if not (spool / f"f{i}.done").exists()]
    with ThreadPoolExecutor(AHEAD) as pool:
        fetched = [pool.submit(slim, fs, p, spool / f"raw{i}.parquet") for i, p in todo[:AHEAD]]
        for n, (i, _) in enumerate(todo):
            local = fetched[n].result()
            if n + AHEAD < len(todo):
                j, p = todo[n + AHEAD]
                fetched.append(pool.submit(slim, fs, p, spool / f"raw{j}.parquet"))
            schema = spool_file(
                local=local, i=i, spool=spool, schema=schema, ra0=ra0, dec0=dec0, sid=sid, shard_of=shard_of
            )


def spool_file(
    local: Path,
    *,
    i: int,
    spool: Path,
    schema: pa.Schema | None,
    ra0: np.ndarray,
    dec0: np.ndarray,
    sid: np.ndarray,
    shard_of: np.ndarray,
) -> pa.Schema | None:
    """Spool one Parquet file's rows near the pixel's stars into per-shard Arrow streams."""
    pad = np.radians(2 * RADIUS_DEG)
    limit = np.sin(np.radians(RADIUS_DEG) / 2) ** 2
    for stale in spool.glob(f"*.{i}.arrow"):
        stale.unlink()
    writers: dict = {}
    for batch in pq.ParquetFile(local).iter_batches(batch_size=BATCH_ROWS, columns=COLS):
        ra = np.radians(batch.column("ra").to_numpy(zero_copy_only=False))
        dec = np.radians(batch.column("dec").to_numpy(zero_copy_only=False))
        rows = np.argsort(dec)
        low = np.searchsorted(dec[rows], dec0 - pad)
        high = np.searchsorted(dec[rows], dec0 + pad)
        picks: dict = {}
        for k in np.flatnonzero(high > low):
            near = rows[low[k] : high[k]]
            hav = (
                np.sin((dec[near] - dec0[k]) / 2) ** 2
                + np.cos(dec[near]) * np.cos(dec0[k]) * np.sin((ra[near] - ra0[k]) / 2) ** 2
            )
            hit = near[hav <= limit]
            if len(hit):
                picks.setdefault(int(shard_of[k]), []).append((hit, sid[k]))
        for shard, parts in picks.items():
            taken = pa.Table.from_batches([batch.take(pa.array(np.concatenate([h for h, _ in parts])))])
            owner = np.concatenate([np.full(len(h), s) for h, s in parts])
            taken = taken.append_column("owner", pa.array(owner))
            schema = schema or pa.schema([f.with_nullable(True) for f in taken.schema])
            if shard not in writers:
                writers[shard] = pa.ipc.new_stream(str(spool / f"{shard}.{i}.arrow"), schema)
            writers[shard].write_table(taken.cast(schema))
    for writer in writers.values():
        writer.close()
    local.unlink()
    (spool / f"f{i}.done").touch()
    return schema


def shards(sid: np.ndarray) -> np.ndarray:
    """Star groups small enough to load whole, about STARS_PER_SHARD stars each."""
    return sid % max(1, len(sid) // STARS_PER_SHARD)


def read_shard(spool: Path, *, shard: int) -> tuple[pa.Table | None, np.ndarray]:
    """Read a shard's spooled rows and their owning star ids."""
    tables = []
    for path in sorted(spool.glob(f"{shard}.*.arrow"), key=lambda f: int(f.name.split(".")[1])):
        with pa.ipc.open_stream(str(path)) as reader:
            tables.append(reader.read_all())
    if not tables:
        return None, np.empty(0, dtype=np.int64)
    table = pa.concat_tables(tables)
    return table.drop_columns(["owner"]), table.column("owner").to_numpy()


def star_rows(table: pa.Table | None, *, owner: np.ndarray, sid: int) -> list[dict]:
    """Return one star's rows as false_positive_run.py's string dicts, in read order, built only while judged."""
    if table is None:
        return []
    rows = table.take(pa.array(np.flatnonzero(owner == sid))).to_pylist()
    return [{k: "" if v is None else str(v).strip() for k, v in row.items()} for row in rows]


def irsa_text(row: dict) -> dict:
    """Format a row's numbers with IRSA's decimals so the rule sees the same text."""
    return {k: f"{float(v):.{IRSA_DECIMALS[k]}f}" if k in IRSA_DECIMALS and v else v for k, v in row.items()}


def result(rows: list[dict]) -> dict:
    """Return a star's exposure and visit counts and its flag at each dmag."""
    good = [r for r in map(irsa_text, rows) if ok(r)]
    v = visits(good)
    return {"exposures": len(good), "visits": len(v), **{str(d): flag(v, d) for d in DMAGS}}


def flagged_rows(sid: int, *, rows: list[dict]) -> list[list]:
    """Return a flagged star's raw rows as CSV rows led by its id."""
    return [[sid] + [r[c] for c in COLS] for r in rows]


def write(path: Path, *, payload: str) -> None:
    """Write a file atomically through a per-process part file."""
    part = path.with_suffix(f".{os.getpid()}.part")
    part.write_text(payload)
    part.replace(path)


def work(pixel: int, idx: Path, pq_dir: Path) -> bool:
    """Search one pixel's stars and write their results; return whether it finished."""
    done = pq_dir / f"p{pixel:05d}.json"
    if done.exists():
        return True
    z = np.load(idx / f"p{pixel:05d}.npz")
    stars = {k: z[k] for k in z.files}
    edge = {int(s) for s, e in zip(stars["sid"], stars["edge"], strict=False) if e}
    spool = idx.parent / f"spool{pixel}"
    spool.mkdir(exist_ok=True)
    for attempt in range(6):
        try:
            read_pixel(pixel, stars=stars, spool=spool)
            break
        except OSError as err:
            print(f"pixel {pixel} attempt {attempt}: {err}", flush=True)
            time.sleep(30 * (attempt + 1))
    else:
        return False
    res, kept = {}, []
    groups = shards(stars["sid"])
    for shard in np.unique(groups):
        table, owner = read_shard(spool, shard=int(shard))
        for sid in map(int, stars["sid"][groups == shard]):
            rows = star_rows(table, owner=owner, sid=sid)
            if sid in edge:
                write(pq_dir / "edge" / f"{sid}.{pixel}.json", payload=json.dumps(rows))
                continue
            res[str(sid)] = result(rows)
            if any(res[str(sid)][str(d)] for d in DMAGS):
                kept += flagged_rows(sid, rows=rows)
    shutil.rmtree(spool)
    if kept:
        with open(pq_dir / f"flagged_p{pixel:05d}.part", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sid"] + COLS)
            w.writerows(kept)
        (pq_dir / f"flagged_p{pixel:05d}.part").replace(pq_dir / f"flagged_p{pixel:05d}.csv")
    write(done, payload=json.dumps(res))
    return True


def finish(root: Path, *, pq_dir: Path) -> int:
    """Judge the edge stars, summarise, and compare with every finished IRSA batch; return the mismatches."""
    tally = {"stars": 0, "with_good_exposure": 0, "evaluable": 0, **{f"flagged_dmag_{d}": 0 for d in DMAGS}}
    sids, sums = [], []

    def add(sid: int, *, v: dict) -> None:
        sids.append(sid)
        sums.append(zlib.crc32(json.dumps(v, sort_keys=True).encode()))
        tally["stars"] += 1
        tally["with_good_exposure"] += v["exposures"] > 0
        if v[str(DMAGS[0])] is not None:
            tally["evaluable"] += 1
            for d in DMAGS:
                tally[f"flagged_dmag_{d}"] += bool(v[str(d)])

    for f in pq_dir.glob("p*.json"):
        for sid, v in json.loads(f.read_text()).items():
            add(int(sid), v=v)
    parts: dict = {}
    for f in (pq_dir / "edge").glob("*.json"):
        parts.setdefault(int(f.name.split(".")[0]), []).append(f)
    with open(pq_dir / "flagged_edge.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sid"] + COLS)
        for sid, files in parts.items():
            rows = [row for f in files for row in json.loads(f.read_text())]
            v = result(rows)
            add(sid, v=v)
            if any(v[str(d)] for d in DMAGS):
                w.writerows(flagged_rows(sid, rows=rows))
    order = np.argsort(np.array(sids))
    ours, crc = np.array(sids)[order], np.array(sums)[order]
    compared, wrong = 0, []
    for f in (root / "fp").glob("c*/b*.json"):
        for sid, v in json.loads(f.read_text()).items():
            at = np.searchsorted(ours, int(sid))
            if at < len(ours) and ours[at] == int(sid):
                compared += 1
                if crc[at] != zlib.crc32(json.dumps(v, sort_keys=True).encode()):
                    wrong.append(sid)
    summary = tally | {"compared_with_irsa": compared, "irsa_mismatches": len(wrong), "mismatch_sample": wrong[:20]}
    write(pq_dir / "summary.json", payload=json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return len(wrong)


def main() -> None:
    """Run one stage of the Parquet search."""
    root, scratch, stage, args = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
    idx, pq_dir = scratch / "idx", root / "pq"
    if stage == "index":
        idx.mkdir(parents=True, exist_ok=True)
        (pq_dir / "edge").mkdir(parents=True, exist_ok=True)
        if not (idx / "DONE").exists():
            index(root, idx)
            (idx / "DONE").touch()
    elif stage == "pending":
        for f in sorted(idx.glob("p*.npz")):
            if not (pq_dir / f"{f.stem}.json").exists():
                print(int(f.stem[1:]))
    elif stage == "pixels":
        total = len(list(idx.glob("p*.npz")))
        for pixel in map(int, args):
            if not work(pixel, idx, pq_dir):
                sys.exit(f"pixel {pixel} failed; the restart resumes it")
            write(root / "PROGRESS", payload=f"{len(list(pq_dir.glob('p*.json')))} {total} pixels\n")
    elif finish(root, pq_dir=pq_dir):
        sys.exit("Parquet differs from finished IRSA batches: stop, the route is not proven")


if __name__ == "__main__":
    main()
