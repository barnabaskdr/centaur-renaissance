"""Read Argelander's 1843 naked-eye magnitudes, as Pritchard's Uranometria Nova Oxoniensis (1885) reprints them, from
the Internet Archive's word-box OCR and match each star to Hipparcos by its 1890 position, writing
dl/pritchard1885.tsv (page, y, R.A., N.P.D., both magnitudes, HIP, offset) from dl/pritchard1885_hocr.html and
dl/hip_main.dat."""

import html
import re
from pathlib import Path

import numpy as np

WORD = re.compile(r'title="bbox (\d+) (\d+) (\d+) (\d+);[^"]*">([^<]*)<')
DIGIT = str.maketrans({"i": "1", "l": "1", "I": "1", "!": "1", "|": "1", "O": "0", "o": "0", "S": "5", ",": "."})
ROW_PX = 32  # half a printed line in the scan's pixels; a cell this close to a magnitude belongs to its star
MATCH_DEG = 0.2  # largest offset accepted between Pritchard's position and the precessed Hipparcos one
V_LIMIT = 7.5  # Hipparcos candidates fainter than this are not naked-eye stars

# Header x minus the "Argel." header x, median over the pages where OCR read all four headers (spread under 20 px)
OFFSET = {"R.A.": -1062, "N.P.D.": -858, "Zenithal": -647, "Argel.": 0}


def argelander(raw: str) -> float | None:
    """Argelander's scale: '5' is magnitude 5, '5-6' between 5 and 6 nearer 5, read as a third of the way."""
    s = re.sub(r"[-.]+", "-", raw.translate(DIGIT)).strip("-")
    if re.fullmatch(r"[1-6]", s):
        return float(s)
    m = re.fullmatch(r"([1-6])-([1-6])", s)
    if m and abs(int(m[1]) - int(m[2])) == 1:
        return int(m[1]) + (int(m[2]) - int(m[1])) / 3
    return None


def number(raw: str) -> float | None:
    """Return an OCR word read as a number, or None where it is not one."""
    s = re.sub(r"[\'\"°]", "", raw.translate(DIGIT)).replace("-", ".").strip(".")
    return float(s) if re.fullmatch(r"\d+(\.\d+)?", s) else None


def pages() -> list[list[tuple[int, int, str]]]:
    """(x, y, text) of every word, per scanned page."""
    text = Path("dl/pritchard1885_hocr.html").read_text(encoding="utf-8")
    return [
        [(int(a), int(b), html.unescape(w).strip()) for a, b, _, _, w in WORD.findall(page)]
        for page in text.split('class="ocr_page"')[1:]
    ]


def parse() -> list[dict]:
    """Return the stars parsed from the OCR pages, one dict per catalogue line."""
    stars = []
    for pno, words in enumerate(pages()):
        anchor = [(x, y) for x, y, w in words if w == "Argel."]
        if not anchor:
            continue
        head = {name: (anchor[0][0] + dx, anchor[0][1]) for name, dx in OFFSET.items()}
        top = anchor[0][1] + 120
        band = {
            "ra_h": (head["R.A."][0] - 50, head["R.A."][0] + 20),
            "ra_m": (head["R.A."][0] + 20, head["R.A."][0] + 120),
            "npd_d": (head["N.P.D."][0] - 40, head["N.P.D."][0] + 45),
            "npd_m": (head["N.P.D."][0] + 45, head["N.P.D."][0] + 140),
            "pmag": (head["Zenithal"][0] - 50, head["Zenithal"][0] + 90),
            "arg": (head["Argel."][0] - 30, head["Argel."][0] + 150),
        }
        body = [(x, y, w) for x, y, w in words if y > top and w]
        anchors = sorted(
            (y, number(w))
            for x, y, w in body
            if band["pmag"][0] <= x < band["pmag"][1] and re.fullmatch(r"\d\.\d\d", w)
        )
        for k, (y, pmag) in enumerate(anchors):
            lo = (anchors[k - 1][0] + y) / 2 if k else y - ROW_PX
            hi = (anchors[k + 1][0] + y) / 2 if k + 1 < len(anchors) else y + ROW_PX
            lo, hi = max(lo, y - ROW_PX), min(hi, y + ROW_PX)
            cell = {
                name: "".join(w for x, yy, w in sorted(body) if a <= x < b and lo <= yy < hi)
                for name, (a, b) in band.items()
            }
            vals = {name: number(cell[name]) for name in ("ra_h", "ra_m", "npd_d", "npd_m")}
            if any(v is None for v in vals.values()):
                continue
            ra_h, ra_m, npd_d, npd_m = (float(vals[n] or 0) for n in ("ra_h", "ra_m", "npd_d", "npd_m"))
            if not (ra_h < 24 and ra_m < 60 and npd_d <= 180 and npd_m < 60):
                continue
            stars.append(
                {
                    "page": pno,
                    "y": y,
                    "ra": 15 * (ra_h + ra_m / 60),
                    "dec": 90 - (npd_d + npd_m / 60),
                    "pmag": pmag,
                    "arg_raw": cell["arg"],
                    "arg": argelander(cell["arg"]),
                }
            )
    return stars


def precess_to_1890(ra: np.ndarray, *, dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IAU 1976 precession from J2000 to the equinox of 1890, angles in degrees."""
    t = (1890.0 - 2000.0) / 100
    zeta, z, theta = (
        np.radians(c / 3600)
        for c in (
            2306.2181 * t + 0.30188 * t**2 + 0.017998 * t**3,
            2306.2181 * t + 1.09468 * t**2 + 0.018203 * t**3,
            2004.3109 * t - 0.42665 * t**2 - 0.041833 * t**3,
        )
    )
    a, d = np.radians(ra), np.radians(dec)
    v = np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])

    def rz(g: float) -> np.ndarray:
        return np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1]])

    ry = np.array([[np.cos(theta), 0, -np.sin(theta)], [0, 1, 0], [np.sin(theta), 0, np.cos(theta)]])
    w = rz(z) @ ry @ rz(zeta) @ v
    return np.degrees(np.arctan2(w[1], w[0])) % 360, np.degrees(np.arcsin(w[2]))


def hipparcos() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return Hipparcos stars to the naked-eye limit with their 1890 positions."""
    hips, ras, decs = [], [], []
    for line in Path("dl/hip_main.dat").read_text(encoding="latin-1").splitlines():
        f = line.split("|")
        try:
            v, ra, dec = float(f[5]), float(f[8]), float(f[9])
        except ValueError:
            continue
        if v > V_LIMIT:
            continue
        pmra, pmde = (float(f[12]) if f[12].strip() else 0.0), (float(f[13]) if f[13].strip() else 0.0)
        dt = 1890.0 - 1991.25
        dec_t = dec + pmde * dt / 3.6e6
        ra_t = ra + pmra * dt / 3.6e6 / max(np.cos(np.radians(dec)), 1e-6)
        hips.append(f[1].strip())
        ras.append(ra_t)
        decs.append(dec_t)
    ra90, dec90 = precess_to_1890(np.array(ras), dec=np.array(decs))
    return hips, ra90, dec90


def main() -> None:
    """Match the parsed stars to Hipparcos and write dl/pritchard1885.tsv."""
    stars = parse()
    hips, hra, hdec = hipparcos()
    hv = np.stack([np.cos(np.radians(hdec)) * np.cos(np.radians(hra)), np.cos(np.radians(hdec)) * np.sin(np.radians(hra)),
                   np.sin(np.radians(hdec))])  # fmt: skip
    lines = ["page\ty\tra1890\tdec1890\tpritchard\targ_raw\targelander\tHIP\toffset_deg"]
    matched = 0
    for s in stars:
        a, d = np.radians(s["ra"]), np.radians(s["dec"])
        sep = np.degrees(
            np.arccos(np.clip(np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]) @ hv, -1, 1))
        )
        k = int(np.argmin(sep))
        hip = hips[k] if sep[k] <= MATCH_DEG else ""
        matched += bool(hip)
        arg = "" if s["arg"] is None else f"{s['arg']:.2f}"
        lines.append(
            f"{s['page']}\t{s['y']}\t{s['ra']:.4f}\t{s['dec']:.4f}\t{s['pmag']:.2f}\t{s['arg_raw']}\t{arg}\t{hip}\t{sep[k]:.3f}"
        )
    Path("dl/pritchard1885.tsv").write_text("\n".join(lines) + "\n")
    with_arg = sum(s["arg"] is not None for s in stars)
    print(f"parsed {len(stars)} star rows; Argelander magnitude read on {with_arg}; matched to Hipparcos {matched}")


if __name__ == "__main__":
    main()
