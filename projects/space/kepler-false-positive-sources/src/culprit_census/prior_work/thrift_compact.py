"""Decode Thrift's compact protocol into nested dicts keyed by field id: enough to read Parquet footers, page
indexes and page headers, which pyarrow does not expose."""

import struct


def _varint(b: bytes, *, i: int) -> tuple[int, int]:
    shift = out = 0
    while True:
        x = b[i]
        i += 1
        out |= (x & 0x7F) << shift
        shift += 7
        if not x & 0x80:
            return out, i


def _zigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _value(b: bytes, *, i: int, kind: int) -> tuple[object, int]:
    if kind in (1, 2):
        return kind == 1, i
    if kind == 3:
        return struct.unpack_from("b", b, i)[0], i + 1
    if kind in (4, 5, 6):
        v, i = _varint(b, i=i)
        return _zigzag(v), i
    if kind == 7:
        return struct.unpack_from("<d", b, i)[0], i + 8
    if kind == 8:
        n, i = _varint(b, i=i)
        return bytes(b[i : i + n]), i + n
    if kind in (9, 10):
        head = b[i]
        i += 1
        n, elem = head >> 4, head & 0x0F
        if n == 15:
            n, i = _varint(b, i=i)
        items = []
        for _ in range(n):
            if elem in (1, 2):  # a bool inside a list is a whole byte
                v, i = b[i] == 1, i + 1
            else:
                v, i = _value(b, i=i, kind=elem)
            items.append(v)
        return items, i
    if kind == 11:
        n, i = _varint(b, i=i)
        if n == 0:
            return {}, i
        kinds = b[i]
        i += 1
        out = {}
        for _ in range(n):
            k, i = _value(b, i=i, kind=kinds >> 4)
            out[k], i = _value(b, i=i, kind=kinds & 0x0F)
        return out, i
    if kind == 12:
        return read_struct(b, i=i)
    raise ValueError(f"unknown thrift compact type {kind}")


def read_struct(b: bytes, *, i: int = 0) -> tuple[dict, int]:
    """Read one struct starting at byte i; return its fields and the offset just past it."""
    out: dict = {}
    fid = 0
    while True:
        head = b[i]
        i += 1
        if head == 0:
            return out, i
        delta, kind = head >> 4, head & 0x0F
        if delta:
            fid += delta
        else:
            v, i = _varint(b, i=i)
            fid = _zigzag(v)
        out[fid], i = _value(b, i=i, kind=kind)
