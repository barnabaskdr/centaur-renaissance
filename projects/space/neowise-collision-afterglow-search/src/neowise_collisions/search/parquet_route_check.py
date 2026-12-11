"""Route test for the G < 14 search: do NEOWISE's public Parquet files give false_positive_run.py's results? For the
finished stars in random HEALPix k5 pixels, read the year files, apply false_positive_run.py's rule unchanged and
compare exposures, visits and flags with its per-batch JSON, and raw rows with its flagged CSV. A star is read from
every pixel its 3 arcsec disc touches. Usage: parquet_route_check.py SEARCH_OUT_DIR OUT_TSV N_PIXELS SEED."""

import csv
import json
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow.fs as pafs
import pyarrow.parquet as pq

ROOT = "nasa-irsa-wise/wise/neowiser/catalogs/p1bs_psd/healpix_k5"
YEARS = [f"year{y}" for y in range(1, 12)] + ["addendum"]
COLS = "ra dec mjd w1mpro w1sigmpro w2mpro w2sigmpro qual_frame cc_flags nb na qi_fact saa_sep moon_masked".split()
RADIUS_DEG = 0.000833333
DMAGS = (0.1, 0.2, 0.3, 0.5)

source = (Path(__file__).parent / "false_positive_run.py").read_text()
rule: dict = {}
exec(
    source[: source.index("def batch(")], rule
)  # the frozen rule itself, without false_positive_run.py's run at import
ok, visits, flag = rule["ok"], rule["visits"], rule["flag"]


def rows_near(fs: pafs.S3FileSystem, *, pixel: int, stars: list[dict]) -> tuple[dict, int]:
    """One pixel's rows within 3 arcsec of each star, as false_positive_run.py's string dicts, and bytes on disk."""
    found: dict = {s["sid"]: [] for s in stars}
    size = 0
    limit = np.sin(np.radians(RADIUS_DEG) / 2) ** 2
    for year in YEARS:
        name = f"neowiser-healpix_k5-{year}.parquet/healpix_k0={pixel // 1024}/healpix_k5={pixel}/part0.snappy.parquet"
        path = f"{ROOT}/{year}/{name}"
        if fs.get_file_info(path).type != pafs.FileType.File:
            continue
        pf = pq.ParquetFile(fs.open_input_file(path))
        wanted = {pf.schema_arrow.get_field_index(c) for c in COLS}
        size += sum(
            pf.metadata.row_group(g).column(c).total_compressed_size
            for g in range(pf.metadata.num_row_groups)
            for c in wanted
        )
        table = pf.read(columns=COLS)
        ra, dec = np.radians(table["ra"].to_numpy()), np.radians(table["dec"].to_numpy())
        order = np.argsort(dec)
        low = np.searchsorted(dec[order], [np.radians(s["dec"] - 2 * RADIUS_DEG) for s in stars])
        high = np.searchsorted(dec[order], [np.radians(s["dec"] + 2 * RADIUS_DEG) for s in stars])
        for s, i, j in zip(stars, low, high, strict=False):
            near = order[i:j]
            r0, d0 = np.radians(s["ra"]), np.radians(s["dec"])
            hav = np.sin((dec[near] - d0) / 2) ** 2 + np.cos(dec[near]) * np.cos(d0) * np.sin((ra[near] - r0) / 2) ** 2
            idx = near[hav <= limit]
            if len(idx):
                for row in table.take(idx).to_pylist():
                    found[s["sid"]].append({k: "" if v is None else str(v).strip() for k, v in row.items()})
    return found, size


def main() -> None:
    """Compare Parquet results with the IRSA run for stars in random pixels."""
    root, out, n_pixels, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    done: dict = {}
    raw: dict = {}
    stars = []
    for path in sorted(root.glob("fp/c*/summary.json")):
        fp = path.parent
        for f in fp.glob("b*.json"):
            done.update(json.loads(f.read_text()))
        for f in fp.glob("flagged_b*.csv"):
            for r in csv.DictReader(open(f)):
                raw.setdefault(r["sid"], []).append(r)
        for r in csv.DictReader(open(root / "chunks" / f"{fp.name}.csv")):
            stars.append({"sid": str(int(r["source_id"])), "ra": float(r["ra"]), "dec": float(r["dec"])})
    by_pixel: dict = {}
    for s in stars:
        vec = hp.ang2vec(s["ra"], s["dec"], lonlat=True)
        for pixel in hp.query_disc(32, vec, np.radians(RADIUS_DEG), inclusive=True, nest=True):
            by_pixel.setdefault(int(pixel), []).append(s)
    pick = np.random.default_rng(seed).choice(sorted(by_pixel), n_pixels, replace=False).tolist()
    fs = pafs.S3FileSystem(anonymous=True, region="us-west-2")
    found: dict = {}
    bytes_read, started = 0, time.time()
    for k, pixel in enumerate(pick):
        rows, size = rows_near(fs, pixel=pixel, stars=by_pixel[pixel])
        bytes_read += size
        for sid, r in rows.items():
            found.setdefault(sid, []).extend(r)
        print(k + 1, pixel, len(by_pixel[pixel]), f"{time.time() - started:.0f} s", flush=True)
    secs = time.time() - started
    # A star is checked only if every pixel it touches was read.
    chosen = set(pick)
    total, same, flagged, same_raw = 0, 0, 0, 0
    with open(out, "w") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow("sid exposures irsa_exposures visits irsa_visits flags irsa_flags same".split())
        for s in stars:
            vec = hp.ang2vec(s["ra"], s["dec"], lonlat=True)
            if not set(hp.query_disc(32, vec, np.radians(RADIUS_DEG), inclusive=True, nest=True).tolist()) <= chosen:
                continue
            good = [r for r in found.get(s["sid"], []) if ok(r)]
            v = visits(good)
            mine = {"exposures": len(good), "visits": len(v), **{str(d): flag(v, d) for d in DMAGS}}
            irsa = done[s["sid"]]
            total += mine == mine
            same += mine == irsa
            w.writerow(
                [
                    s["sid"],
                    mine["exposures"],
                    irsa["exposures"],
                    mine["visits"],
                    irsa["visits"],
                    [mine[str(d)] for d in DMAGS],
                    [irsa[str(d)] for d in DMAGS],
                    mine == irsa,
                ]
            )
            if s["sid"] in raw:
                flagged += 1
                keys = "mjd w1mpro w1sigmpro w2mpro w2sigmpro".split()
                a = sorted(tuple(float(r[k] or "nan") for k in keys) for r in found[s["sid"]])
                b = sorted(tuple(float(r[k] or "nan") for k in keys) for r in raw[s["sid"]])
                same_raw += len(a) == len(b) and bool(np.allclose(a, b, atol=1e-7, rtol=0, equal_nan=True))
    print(
        f"stars {total} same {same}; flagged {flagged} raw same {same_raw}; "
        f"{bytes_read / 1e9:.2f} GB, {secs:.0f} s, {n_pixels} pixels, {bytes_read / 1e6 / secs:.1f} MB/s"
    )


main()
