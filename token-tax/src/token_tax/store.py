"""Atomic per-cell outputs and sha256sum-style manifests under `work/`.

A cell file that exists is complete, because every write lands under a temporary name and is then renamed. A step is
done when its named final file exists, which it writes last.
"""

import hashlib
import json
import os
import unicodedata
from collections.abc import Iterable
from pathlib import Path

from token_tax.config import ROOT

WORK = ROOT / "work"


def step_dir(step: str) -> Path:
    """Return `work/<step>/`, creating it."""
    path = WORK / step
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_atomic(path: Path, *, data: bytes) -> None:
    """Write bytes to a temporary sibling unique to this process, then rename it over the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def canonical_jsonl(rows: Iterable[dict], *, key: tuple[str, ...]) -> bytes:
    """Return rows as NFC, LF-terminated UTF-8 JSONL, sorted on `key`, with fields in insertion order."""
    normalised = [
        {k: unicodedata.normalize("NFC", v) if isinstance(v, str) else v for k, v in row.items()} for row in rows
    ]
    normalised.sort(key=lambda row: tuple(row[k] for k in key))
    lines = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in normalised)
    return "".join(lines).encode("utf-8")


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(directory: Path, *, extra: dict[str, str]) -> str:
    """Write `manifest.sha256` over every `*.jsonl` under a directory plus `extra` lines and return the overall hash."""
    lines = [f"{sha256_file(path=p)}  {p.relative_to(directory).as_posix()}" for p in directory.rglob("*.jsonl")]
    lines += [f"{digest}  {name}" for name, digest in extra.items()]
    body = "".join(f"{line}\n" for line in sorted(lines))
    write_atomic(path=directory / "manifest.sha256", data=body.encode("utf-8"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def write_json(path: Path, *, payload: object) -> None:
    """Write indented JSON atomically."""
    write_atomic(path=path, data=(json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
