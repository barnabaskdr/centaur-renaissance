"""Roadmap #005.1: toolchain fingerprints of 3301's own artefacts: JPEG quantisation tables (as an IJG quality),
markers and ICC profiles per year; whether OutGuess re-encodes; MP3 tags; signature and server version strings; the
Ubuntu, Debian and Ghostscript releases those match (Launchpad, sources.debian.org, GitHub).
Usage: lab.py run cicada-liber-primus liber_primus.forensics.image_files.toolchain_fingerprints
"""

import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageCms
from PIL.JpegImagePlugin import JpegImageFile

from liber_primus.core import gematria as lp

ASSETS = lp.RAW / "cicada3301" / "assets"
PAGES = lp.RAW / "iddqd" / "liber-primus__images--full"
MD = lp.RAW / "cicada3301"
OUTGUESS = lp.WORK / "tools" / "outguess" / "outguess"
LAUNCHPAD = "https://api.launchpad.net/1.0/ubuntu/+archive/primary?ws.op=getPublishedSources&source_name={s}&distro_series=https://api.launchpad.net/1.0/ubuntu/{d}&exact_match=true&pocket={p}"
GS_ICC = "https://raw.githubusercontent.com/ArtifexSoftware/ghostpdl/{t}/{p}default_rgb.icc"
GS_TAGS = ["ghostpdl-9.05", "ghostpdl-9.10", "ghostpdl-9.16", "ghostpdl-9.20", "master"]

# IJG (libjpeg) Annex K base tables in natural order, scaled per jcparam.c's jpeg_quality_scaling.
LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]  # fmt: skip
CHROMA = [17, 18, 24, 47] + [99] * 4 + [18, 21, 26, 66] + [99] * 4 + [24, 26, 56] + [99] * 5 + [47, 66] + [99] * 38
ZIGZAG = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14,
    21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53,
    60, 61, 54, 47, 55, 62, 63,
]  # fmt: skip


def ijg(base: list[int], *, q: int) -> list[int]:
    """Return the IJG table for quality q with baseline clamping."""
    s = 5000 // q if q < 50 else 200 - 2 * q
    return [min(255, max(1, (b * s + 50) // 100)) for b in base]


def natural(table: list[int]) -> list[int]:
    """Return a quantisation table converted from zigzag to natural order."""
    out = [0] * 64
    for k, pos in enumerate(ZIGZAG):
        out[pos] = table[k]
    return out


def quality(qt: dict[int, list[int]]) -> str:
    # Pillow returns tables in zigzag order since 8.3; both orders are tried so the match does not depend on it.
    """Return the IJG quality that reproduces a JPEG quantisation table, or a no-match label."""
    for order in ("zigzag", "natural"):
        tabs = {k: (natural(v) if order == "zigzag" else list(v)) for k, v in qt.items()}
        for q in range(1, 101):
            if tabs.get(0) == ijg(LUMA, q=q) and (1 not in tabs or tabs[1] == ijg(CHROMA, q=q)):
                return f"IJG q{q}"
    return "non-IJG " + ",".join(str(v[0]) for v in qt.values())


def markers(data: bytes) -> list[str]:
    """Return the marker segments of a JPEG up to the scan start."""
    out, i = [], 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        m = data[i + 1]
        if m == 0xDA:
            break
        n = int.from_bytes(data[i + 2 : i + 4], "big")
        seg = data[i + 4 : i + 2 + n]
        if 0xE0 <= m <= 0xEF:
            out.append(f"APP{m - 0xE0}:{seg[:12].split(b'\0')[0].decode('latin-1')}")
        elif m == 0xFE:
            out.append(f"COM:{seg[:40].decode('latin-1')!r}")
        elif m in (0xC0, 0xC1, 0xC2):
            out.append({0xC0: "SOF0", 0xC1: "SOF1", 0xC2: "SOF2-progressive"}[m])
        elif m == 0xC4:
            out.append("DHT")
        i += 2 + n
    return out


def jpeg_row(path: Path) -> str:
    """Return the one-line toolchain fingerprint of a JPEG file."""
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        return f"{path.relative_to(lp.RAW)}: not a JPEG at offset 0"
    with Image.open(path) as im:
        if not isinstance(im, JpegImageFile):
            return f"{path.relative_to(lp.RAW)}: JPEG magic but PIL reads {im.format}"
        q = quality(im.quantization)
        sub = getattr(im, "layer", None)
        sampling = ",".join(f"{h}x{v}" for _, h, v, _ in sub) if sub else "?"
        size = f"{im.size[0]}x{im.size[1]}"
        mode = im.mode
        icc = im.info.get("icc_profile")
    if icc:
        desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
        prof = f"ICC '{desc}' sha {hashlib.sha256(icc).hexdigest()[:12]}"
    else:
        prof = "no ICC"
    mk = markers(data)
    dht = mk.count("DHT")
    tags = [m for m in mk if m != "DHT"]
    tail = len(data) - (data.rfind(b"\xff\xd9") + 2)
    return f"{q:12s} {mode:4s} {sampling:15s} {size:10s} DHT×{dht} tail+{tail} {prof} {' '.join(tags)}"


def mp3_row(path: Path) -> str:
    """Return the one-line tag and encoder fingerprint of an MP3 file."""
    data = path.read_bytes()
    id3 = f"ID3v2.{data[3]}" if data[:3] == b"ID3" else "no ID3v2"
    frames = sorted({m.decode() for m in re.findall(rb"(T[A-Z0-9]{3})\0\0", data[:4096])})
    lame = re.search(rb"(LAME|Lavf|Lavc)[0-9a-z. ]{0,9}", data[:65536])
    enc = re.findall(rb"TSSE\0\0\0.\0\0.([ -~]{1,60})", data[:4096])
    xing = "Xing" if b"Xing" in data[:65536] else "Info" if b"Info" in data[:65536] else "no Xing/Info"
    tail = "ID3v1" if data[-128:-125] == b"TAG" else "no ID3v1"
    return (
        f"{path.relative_to(lp.RAW)}: {id3} frames {frames} encoder {lame.group().decode('latin-1') if lame else '-'}"
        f" TSSE {[e.decode('latin-1') for e in enc]} {xing} {tail}"
    )


def fetch(url: str) -> bytes:
    """Return the bytes of a URL fetched with a 60 second timeout."""
    with urlopen(url, timeout=60) as r:
        return r.read()


def versions(source: str, *, series: str, pocket: str) -> list[str]:
    """Return the dated package versions Launchpad lists for a source, series and pocket."""
    data = json.loads(fetch(LAUNCHPAD.format(s=source, d=series, p=pocket)))
    rows = {((e["date_published"] or "")[:10], e["source_package_version"]) for e in data["entries"]}
    return [f"{v} {d}" for d, v in sorted(rows)]


def main() -> None:
    """Print the fingerprints of the page JPEGs, other artefacts and the matching release versions."""
    print("== LP2 page JPEGs (iddqd full-resolution release) ==")
    pages = Counter()
    for p in sorted(PAGES.glob("*.jpg")):
        row = jpeg_row(path=p)
        pages[re.sub(r"\d+x\d+ ", "", row)] += 1
    for row, n in pages.most_common():
        print(f"  {n:3d} × {row}")
    print("\n== 3301 images in the archived stages ==")
    for p in sorted(ASSETS.rglob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".rev") and p.is_file():
            print(f"  {p.relative_to(ASSETS)!s:55s} {jpeg_row(path=p)}")
    print("\n== MP3 ==")
    for p in sorted(ASSETS.rglob("*")):
        if p.suffix.lower() == ".mp3":
            print(f"  {mp3_row(path=p)}")
    print("\n== Signature and server strings in the archived texts ==")
    for f in sorted(MD.glob("*.md")) + sorted(ASSETS.rglob("*.asc")) + sorted(ASSETS.rglob("*.txt")):
        text = f.read_text(errors="replace")
        found = Counter(re.findall(r"Version: [^\n<]+|Server(?: Version)?:\s*[^\n<]+|Hash: \w+", text))
        if found:
            print(f"  {f.relative_to(MD)}: {dict(found)}")
    print("\n== Does OutGuess re-encode? (embed 13 bytes into LP page 20) ==")
    with tempfile.TemporaryDirectory() as tmp:
        msg, out = Path(tmp) / "m.txt", Path(tmp) / "o.jpg"
        msg.write_text("test message\n")
        subprocess.run(
            [str(OUTGUESS), "-d", str(msg), str(PAGES / "20.jpg"), str(out)], check=True, capture_output=True
        )
        print(f"  input  {jpeg_row(path=PAGES / '20.jpg')}")
        print(f"  output {jpeg_row(path=out)}")
    print("\n== Ghostscript default_rgb.icc by release ==")
    for tag in GS_TAGS:
        for prefix in ("gs/iccprofiles/", "iccprofiles/"):
            try:
                print(
                    f"  {tag:14s} {prefix:16s} sha {hashlib.sha256(fetch(GS_ICC.format(t=tag, p=prefix))).hexdigest()[:12]}"
                )
            except OSError:
                continue
    print("\n== Package versions (Launchpad Release pocket, latest published; security pocket by date) ==")
    for source in (
        "gnupg",
        "apache2",
        "perl",
        "python2.7",
        "openssl",
        "eglibc",
        "ghostscript",
        "imagemagick",
        "outguess",
    ):
        print(f"  precise {source}: {versions(source=source, series='precise', pocket='Release')[-1]}")
    print(f"  trusty gnupg: {versions(source='gnupg', series='trusty', pocket='Release')[-1]}")
    print(f"  precise apache2 security: {versions(source='apache2', series='precise', pocket='Security')}")
    debian = json.loads(fetch("https://sources.debian.org/api/src/gnupg/"))["versions"]
    print(f"  debian gnupg 1.4: {[(v['version'], v['suites']) for v in debian if v['version'].startswith('1.4.1')]}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
