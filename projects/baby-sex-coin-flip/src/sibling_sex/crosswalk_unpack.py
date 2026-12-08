"""Write the Census Tree 1900-1910 HISTID pairs to linked_sex.LINKS, reading ICPSR's wrapped inner zips.
Each inner .zip in ICPSR's package is a zstd frame around a real zip whose CSV member is Deflate64, which zipfile cannot
open, so this unwraps the frame, inflates the member with inflate64 (root .venv) and hands linked_sex.build the same
HISTID pairs its frozen links() would have written, plus the tree flag and sex the sibling-copy test reads."""

import struct
import sys
import zipfile
from compression import zstd
from pathlib import Path

import inflate64
import polars as pl

ZIP, WORK = Path(sys.argv[1]), Path(sys.argv[2])
LINKS = WORK / "census_tree_1900_1910.parquet"
COLS = ["histid1900", "histid1910", "family_tree", "sex"]  # the tree flag and sex feed sibling_copy.py
CHUNK = 1 << 20


# ICPSR's men's inner .zip is a multi-frame zstd stream around a zip; the women's is a plain zip.
def _unwrap(src, *, dst: Path) -> None:
    raw = dst.with_suffix(".raw")
    with raw.open("wb") as out:
        while chunk := src.read(CHUNK):
            out.write(chunk)
    with raw.open("rb") as f:
        is_zip = f.read(4) == b"PK\x03\x04"
    if is_zip:
        raw.rename(dst)
        return
    with zstd.ZstdFile(raw) as frames, dst.open("wb") as out:
        while chunk := frames.read(CHUNK):
            out.write(chunk)
    raw.unlink()


def _inflate(inner: Path, *, out: Path) -> None:
    with zipfile.ZipFile(inner) as z:
        info = next(i for i in z.infolist() if i.filename.endswith(".csv"))
    with inner.open("rb") as f, out.open("wb") as dst:
        f.seek(info.header_offset)
        name_len, extra_len = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(name_len + extra_len, 1)
        inflater, left = inflate64.Inflater(), info.compress_size
        while left:
            chunk = f.read(min(left, CHUNK))
            left -= len(chunk)
            dst.write(inflater.inflate(chunk))
    if out.stat().st_size != info.file_size:
        raise ValueError(f"{out}: {out.stat().st_size} bytes, header says {info.file_size}")


def main() -> None:
    """Unpack both sexes' CSVs and write their HISTID pairs to one parquet."""
    WORK.mkdir(exist_ok=True)
    parts = []
    with zipfile.ZipFile(ZIP) as outer:
        for name in (n for n in outer.namelist() if n.endswith(".zip")):
            inner, csv = WORK / Path(name).name, WORK / (Path(name).stem + ".csv")
            with outer.open(name) as src:
                _unwrap(src, dst=inner)
            _inflate(inner=inner, out=csv)
            inner.unlink()
            part = pl.read_csv(
                csv, columns=COLS, schema_overrides={**dict.fromkeys(COLS, pl.String), "family_tree": pl.Int8}
            )
            csv.unlink()
            print(f"{name}: {part.height:,} links")
            parts.append(part)
    d = pl.concat(parts)
    print(f"links {d.height:,}; distinct 1900 ids {d['histid1900'].n_unique():,}")
    d.write_parquet(LINKS)


main()
