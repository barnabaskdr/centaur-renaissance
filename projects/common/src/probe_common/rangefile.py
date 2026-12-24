"""A read-only, seekable file over HTTP Range requests, so pyarrow reads a remote Parquet file's footer and only the
column chunks asked for, not the whole object. Retries transient failures; any other status raises."""

import io
import time

import httpx

from probe_common.net import client

RETRIES = 5
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class RangeFile(io.RawIOBase):
    """Read URL by byte ranges through one shared client."""

    def __init__(self, url: str, *, http: httpx.Client | None = None) -> None:
        self.url, self.http, self.pos = url, http or client(timeout=120), 0
        self.size = int(self._get(headers={"Range": "bytes=0-0"}).headers["Content-Range"].rsplit("/", 1)[1])
        self.bytes_read = 0

    def _get(self, *, headers: dict[str, str]) -> httpx.Response:
        for attempt in range(RETRIES):
            try:
                r = self.http.get(self.url, headers=headers)
            except httpx.TransportError:
                if attempt == RETRIES - 1:
                    raise
            else:
                if r.status_code not in RETRY_STATUS or attempt == RETRIES - 1:
                    return r.raise_for_status()
            time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer) -> int:  # noqa: ANN001 - io.RawIOBase passes a writable buffer
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        data = self._get(headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}).content
        buffer[: len(data)] = data
        self.pos += len(data)
        self.bytes_read += len(data)
        return len(data)
