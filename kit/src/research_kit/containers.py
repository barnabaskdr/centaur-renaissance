"""Hold a folder of many small files as immutable zip shards `<folder>.<n>.zip` beside it, plus any loose files.

A `Store` reads the union, including shards packed at an ancestor or a subfolder, a loose file or later shard winning;
`pack` moves only loose files into a new verified shard, so no closed shard is rewritten and a crash leaves them."""

from __future__ import annotations

import os
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

# Already-compressed formats are stored; deflating them costs time and saves nothing.
STORED = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif", ".mseed", ".gz", ".zst", ".parquet", ".fits"})
SHARD = re.compile(r"(.+)\.(\d+)\.zip")


def _glob_escape(name: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", name)


def shards(folder: Path) -> list[Path]:
    """List the folder's own shards, beside it, in write order."""
    folder = folder.resolve()  # probe folders reach store folders through links; shards sit beside the real one
    beside = folder.parent.glob(f"{_glob_escape(folder.name)}.*.zip")
    found = [(int(m[2]), p) for p in beside if (m := SHARD.fullmatch(p.name)) and m[1] == folder.name]
    return [p for _, p in sorted(found)]


def _walk(folder: Path) -> tuple[list[str], list[tuple[str, Path]]]:
    """Return the loose names under FOLDER and each subfolder shard with the prefix its members take, in write order."""
    loose, nested = [], []
    if folder.is_dir():
        for dirpath, _dirs, files in os.walk(folder):
            rel = os.path.relpath(dirpath, folder)
            base = "" if rel == "." else f"{PurePosixPath(rel).as_posix()}/"
            for f in files:
                if m := SHARD.fullmatch(f):
                    nested.append((f"{base}{m[1]}/", int(m[2]), Path(dirpath, f)))
                else:
                    loose.append(f"{base}{f}")
    return sorted(loose), [(prefix, path) for prefix, _, path in sorted(nested)]


def _matches(name: str, pattern: str) -> bool:
    return pattern == "*" or PurePosixPath(name).full_match(pattern)


class Store:
    """Open a folder's loose files and every shard holding its members once, for listing and reads by name."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder = folder.resolve()
        self._zips: list[zipfile.ZipFile] = []
        self._source: dict[str, tuple[zipfile.ZipFile, str] | None] = {}
        for ancestor in reversed(folder.parents[:-1]):
            for path in shards(ancestor):
                self._add(path, strip=f"{folder.relative_to(ancestor).as_posix()}/", add="")
        for path in shards(folder):
            self._add(path, strip="", add="")
        loose, nested = _walk(folder)
        for prefix, path in nested:
            self._add(path, strip="", add=prefix)
        self._source.update(dict.fromkeys(loose))

    def _add(self, path: Path, *, strip: str, add: str) -> None:
        z = zipfile.ZipFile(path)
        self._zips.append(z)
        for member in z.namelist():
            if member.startswith(strip):
                self._source[add + member[len(strip) :]] = (z, member)

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_: object) -> None:
        for z in self._zips:
            z.close()

    def __contains__(self, name: object) -> bool:
        return name in self._source

    def names(self, pattern: str = "*") -> list[str]:
        """List member names matching PATTERN, a glob relative to the folder."""
        return sorted(n for n in self._source if _matches(n, pattern))

    def read(self, name: str) -> bytes:
        """Return a member's bytes, the loose copy or the latest shard's."""
        source = self._source[name]
        return (self.folder / name).read_bytes() if source is None else source[0].read(source[1])

    def get(self, name: str) -> bytes | None:
        """Return a member's bytes, a loose file written since the store opened included, or None when absent."""
        if (path := self.folder / name).is_file():
            return path.read_bytes()
        source = self._source.get(name)
        return None if source is None else source[0].read(source[1])


def names(folder: Path, pattern: str = "*") -> list[str]:
    """List every member name matching PATTERN across the loose files and shards."""
    with Store(folder) as store:
        return store.names(pattern)


def members(folder: Path, pattern: str = "*") -> Iterator[tuple[str, bytes]]:
    """Yield (name, bytes) for each matching member, newest copy only, in name order."""
    with Store(folder) as store:
        for name in store.names(pattern):
            yield name, store.read(name)


def pack(folder: Path) -> Path | None:
    """Move the folder's loose files into a new shard, deleting them only once the shard reads back whole."""
    folder = folder.resolve()
    loose = _walk(folder)[0]
    if not loose:
        return None
    existing = shards(folder)
    index = int(existing[-1].name.rsplit(".", 2)[1]) + 1 if existing else 0
    final = folder.parent / f"{folder.name}.{index}.zip"
    tmp = final.with_name(f"{final.name}.tmp")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for name in loose:
            stored = PurePosixPath(name).suffix.lower() in STORED
            z.write(folder / name, arcname=name, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    with zipfile.ZipFile(tmp) as z:
        sizes = {i.filename: i.file_size for i in z.infolist()}
        if (bad := z.testzip()) is not None or sorted(sizes) != loose:
            tmp.unlink()
            raise OSError(f"{tmp}: shard failed verification at {bad or 'its member list'}; loose files kept")
        for name in loose:
            if sizes[name] != (folder / name).stat().st_size:
                tmp.unlink()
                raise OSError(f"{tmp}: {name} changed while packing; loose files kept")
    os.replace(tmp, final)
    for name in loose:
        (folder / name).unlink()
    for dirpath, _dirs, _files in sorted(os.walk(folder), reverse=True):
        if Path(dirpath) != folder and not os.listdir(dirpath):
            os.rmdir(dirpath)
    return final


def unpack(folder: Path, dest: Path) -> int:
    """Write every member as a loose file under DEST, returning the count."""
    count = 0
    for name, data in members(folder):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        count += 1
    return count
