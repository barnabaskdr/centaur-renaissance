"""Roadmap #005 addendum: timestamps and tool strings embedded in 3301's local 2012-2016 files and the LP page JPEGs
(git clones keep no file times): JPEG APP/COM segments, PNG text and time chunks, gzip headers, ID3 frames and the
LAME tag. Location, camera-serial and owner fields are skipped by name, keeping to the bet's no-identification rule.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.image_files.embedded_metadata
"""

import re
import struct
import sys
from collections import Counter
from pathlib import Path

from liber_primus.core import gematria as lp

RAW = lp.RAW
ROOTS = (RAW / "cicada3301" / "assets", RAW / "iddqd" / "liber-primus__images--full")
SKIP = re.compile(rb"GPS|Serial|Owner|Artist|Copyright|Author|Creator(?!Tool)|BodySerial|CameraOwner", re.I)


def jpeg(b: bytes) -> list[str]:
    """Return the embedded strings of a JPEG: APP and COM segments, skipping location and owner fields."""
    out, i = [], 2
    while i + 4 <= len(b) and b[i] == 0xFF:
        m, n = b[i + 1], struct.unpack(">H", b[i + 2 : i + 4])[0]
        seg = b[i + 4 : i + 2 + n]
        if m == 0xDA:
            break
        if m == 0xFE:
            out.append(f"COM {seg[:80]!r}")
        elif m == 0xE0 and seg.startswith(b"JFIF"):
            out.append(f"JFIF {seg[5]}.{seg[6]:02d} density {seg[7]} {struct.unpack('>HH', seg[8:12])}")
        elif m == 0xE1 and seg.startswith(b"Exif"):
            out.append("EXIF " + exif_strings(seg=seg))
        elif m == 0xE1 and b"xmp" in seg[:40].lower():
            tags = re.findall(
                rb"(xmp:\w+Date|xmp:CreatorTool|photoshop:\w*Date|stEvt:softwareAgent)[=>\"]+([^<\"]{1,60})", seg
            )
            out.append("XMP " + "; ".join(f"{k.decode()}={v.decode(errors='replace')}" for k, v in tags))
        elif m == 0xE2 and seg.startswith(b"ICC_PROFILE"):
            desc = re.search(rb"desc\x00{4}\x00{4}.{4}([ -~]{3,60})", seg, re.S)
            out.append(f"ICC {desc.group(1).decode() if desc else '?'}")
        elif m == 0xED:
            out.append("APP13 Photoshop IRB")
        elif 0xE0 <= m <= 0xEF:
            out.append(f"APP{m - 0xE0} {seg[:12]!r}")
        i += 2 + n
    return out


def exif_strings(seg: bytes) -> str:
    """Return the printable date and software strings of an EXIF block."""
    keep = [s for s in re.findall(rb"[ -~]{4,64}", seg) if not SKIP.search(s)]
    dates = sorted({s.decode() for s in keep if re.fullmatch(rb"\d{4}:\d\d:\d\d \d\d:\d\d:\d\d", s)})
    soft = sorted({s.decode() for s in keep if re.search(rb"[A-Za-z]{3}", s) and not s.startswith(b"Exif")})[:6]
    return f"dates {dates} strings {soft}"


def png(b: bytes) -> list[str]:
    """Return the text and time chunks of a PNG."""
    out, i = [], 8
    while i + 8 <= len(b):
        n, kind = struct.unpack(">I4s", b[i : i + 8])
        data = b[i + 8 : i + 8 + n]
        if kind == b"tIME":
            out.append("tIME {}-{:02d}-{:02d} {:02d}:{:02d}:{:02d}".format(*struct.unpack(">HBBBBB", data)))
        elif kind in (b"tEXt", b"iTXt", b"zTXt") and not SKIP.search(data[:40]):
            out.append(f"{kind.decode()} {data[:100]!r}")
        i += 12 + n
    return out


def gzip_header(b: bytes) -> list[str]:
    """Return the modification time, OS byte and file name of a gzip header."""
    mtime, os_byte = struct.unpack("<I", b[4:8])[0], b[9]
    name = b[10 : b.index(b"\0", 10)] if b[3] & 8 else b""
    return [f"gzip mtime {mtime} OS {os_byte} name {name!r}"]


def id3(b: bytes) -> list[str]:
    """Return the text frames of an ID3 tag, skipping owner fields."""
    out = []
    size = sum(x << (7 * (3 - k)) for k, x in enumerate(b[6:10]))
    i = 10
    while i + 10 <= 10 + size and b[i] != 0:
        fid, n = b[i : i + 4], struct.unpack(">I", b[i + 4 : i + 8])[0]
        if fid in (b"TENC", b"TSSE", b"TYER", b"TDRC", b"TDAT", b"TIME", b"COMM", b"TIT2", b"TALB", b"TPE1"):
            out.append(f"{fid.decode()} {b[i + 10 : i + 10 + n][:80]!r}")
        i += 10 + n
    lame = re.search(rb"(LAME|Lavf|Lavc)[0-9.a-z]{0,12}", b[:200_000])
    if lame:
        out.append(f"encoder {lame.group(0)!r}")
    return out


def scan(p: Path) -> list[str]:
    """Return the embedded metadata strings of a file by its detected format."""
    b = p.read_bytes()
    if b[:2] == b"\xff\xd8":
        return jpeg(b=b)
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return png(b=b)
    if b[:2] == b"\x1f\x8b":
        return gzip_header(b=b)
    if b[:3] == b"ID3":
        return id3(b=b)
    if b[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xfa"):
        return id3(b=b"ID3\x03\x00\x00\x00\x00\x00\x00" + b)
    return []


def main() -> None:
    """List embedded timestamps and tool strings across every file under the roots and summarise them."""
    files = sorted(p for root in ROOTS for p in root.rglob("*") if p.is_file())
    print(
        f"python {sys.version.split()[0]}; files {len(files)} under {', '.join(str(r.relative_to(RAW)) for r in ROOTS)}"
    )
    summary: Counter[str] = Counter()
    for p in files:
        for line in scan(p=p):
            key = re.sub(r"\d", "#", line)[:70]
            summary[key] += 1
            if not line.startswith(("JFIF", "ICC")):
                print(f"{p.relative_to(RAW)}: {line}")
    print("segment kinds across all files:")
    for k, n in summary.most_common(40):
        print(f"   {n:4d}  {k}")


if __name__ == "__main__":
    main()
