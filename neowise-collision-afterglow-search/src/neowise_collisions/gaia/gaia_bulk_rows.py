"""Pull 6733428488637673984's rows from Gaia DR4 bulk Parquet products on ESA's CDN, reading only byte ranges.

Files sit in `region=<code>` folders, a code being a nested HEALPix path (base pixel 0–B, then base-4 digits) that
prefixes the star's level-12 path. Usage: gaia_bulk_rows.py OUT PRODUCT_PATH… (e.g. Photometry/EpochPhotometry)"""

import io
import re
import sys
import time
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = 6733428488637673984
CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4"
LISTING = "https://gaia-dr4.eu-1.cdn77-storage.com/"  # the CDN's S3 origin, which lists keys with their sizes
_PIX = SOURCE >> 35  # source_id carries its nested level-12 HEALPix index above bit 35
PATH = "0123456789AB"[_PIX >> 24] + "".join(str((_PIX >> (2 * (11 - i))) & 3) for i in range(12))
CLIENT = httpx.Client(headers={"User-Agent": "gaia-bulk-rows/1 (single-source research script)"}, timeout=300,
                      follow_redirects=True)  # fmt: skip


def _get(url: str, *, headers: dict[str, str] | None = None, params: dict[str, str] | None = None) -> httpx.Response:
    for wait in (10, 30, 90, 270, 0):
        try:
            r = CLIENT.get(url, headers=headers, params=params)
            if r.status_code < 500 and r.status_code != 429:  # the listing origin rate-limits with 429
                return r.raise_for_status()
        except httpx.TransportError as err:
            print(f"⚠️ {url}: {err!r}", flush=True)
        if wait:
            time.sleep(wait)
    raise RuntimeError(f"{url} kept failing after retries")


class RangeFile(io.RawIOBase):
    """A seekable read-only view of one HTTP object, fetching only the ranges pyarrow asks for."""

    def __init__(self, url: str, *, size: int) -> None:
        self.url, self.size, self.pos = url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def read(self, size: int = -1) -> bytes:
        end = self.size if size < 0 else min(self.size, self.pos + size)
        if end <= self.pos:
            return b""
        r = _get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"})
        if r.status_code != 206:
            raise RuntimeError(f"{self.url} ignored the Range header (HTTP {r.status_code})")
        self.pos += len(r.content)
        return r.content

    def readinto(self, b: bytearray | memoryview) -> int:  # ty: ignore[invalid-method-override]  # io's buffer type
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _bounds(meta: pq.FileMetaData) -> tuple[int, int]:
    col = meta.schema.names.index("source_id")
    stats = [meta.row_group(i).column(col).statistics for i in range(meta.num_row_groups)]
    return min(int(s.min) for s in stats if s), max(int(s.max) for s in stats if s)


def _rows(product: str) -> tuple[str, pa.Table | None]:
    files = []
    for k in range(1, len(PATH) + 1):  # some products ship no _data_file_sizes.txt, so list each candidate region
        r = _get(LISTING, params={"list-type": "2", "prefix": f"Gaia/gdr4/{product}/data/region={PATH[:k]}/"})
        keys = re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", r.text)
        files += sorted((f"{CDN}/{key.removeprefix('Gaia/gdr4/')}", int(size)) for key, size in keys)
    for url, size in files:
        pf = pq.ParquetFile(RangeFile(url, size=size), pre_buffer=False)
        if "source_id" not in pf.schema_arrow.names:
            print(f"· {product}: no source_id column, skipped", flush=True)
            return "", None
        first, last = _bounds(pf.metadata)
        print(f"· {url.rsplit('/', 1)[1]}: source_id {first}–{last}", flush=True)
        if not first <= SOURCE <= last:
            continue
        hits = []
        for batch in pf.iter_batches(batch_size=20_000):
            hit = batch.filter(pa.array(batch["source_id"].to_numpy() == SOURCE))  # one group is a whole file
            if hit.num_rows:
                hits.append(hit)
        return url, pa.Table.from_batches(hits) if hits else None
    return "", None


def main() -> None:
    """Write each product's rows for the star, saying which file held them, or that none did."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for product in sys.argv[2:]:
        name = product.rstrip("/").rsplit("/", 1)[-1]
        if (out / f"bulk_{name}.parquet").exists():
            continue
        url, table = _rows(product)
        if table is None:
            print(f"❌ {name}: no rows for {SOURCE}")
            continue
        pq.write_table(table, out / f"bulk_{name}.parquet")
        print(f"✅ {name}: {table.num_rows} row(s) from {url}")


if __name__ == "__main__":
    main()
