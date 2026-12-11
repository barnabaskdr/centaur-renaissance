"""Bound the share of Hungarian maize that cannot reach a paying field size, from KSH Agrárcenzus 2020 table 5.8
(maize sown area by the holding's arable-land class; probe.md, frozen 2026-12-10f). A holding's arable area is at
least its maize area, which is at least its largest maize field. Usage: lab.py run hungary-gm-crops-net-benefit
gmo_ban.bounds.farm_size_bound"""

import json
import math
import re
import ssl
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import certifi

from gmo_ban.outbreak_years import BUFFER_M, REFUGE, S, gain

KSH = "https://ksh.hu/docs/eng/agrar/ac2020/ac2020_eng.xlsx"
EUROSTAT = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/apro_cpsh1"
    "?geo=HU&crops=C1500&strucpro=AR_THS_HA&time=2020"
)
TS = (1.0, 0.34, 0.23)
VOID_OFF = 0.10
CTX = ssl.create_default_context(cafile=certifi.where())
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _fetch(*, url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120, context=CTX) as r:
            dest.write_bytes(r.read())
    return dest


def area_at(*, t: float, loss: str) -> float:
    """Return the square field area, ha, at which break-even f* equals t (central refuge, 400 m strip)."""
    k = S / (gain(loss=loss) * t) / (1 - REFUGE["central"])
    return math.inf if k >= 1 else (BUFFER_M / (1 - k)) ** 2 / 1e4


def classes() -> list[tuple[float, float, float]]:
    """Return 2020 (low, high, maize ha) rows of table 5.8; labels are 'a–b', '<b' or 'a≤', in hectares."""
    rows = _sheet(path=_fetch(url=KSH, dest=Path("dl/ac2020_eng.xlsx")), name="5.8")
    width = max(len(rows[1]), len(rows[2]))
    head = [str(c or "").strip().lower() for r in rows[1:3] for c in r + [None] * (width - len(r))]
    col = head.index("maize") % width
    out = []
    for r in rows[3:]:
        if len(r) <= col or r[0] != 2020 or not isinstance(r[1], str):
            continue
        lab = r[1].replace(" ", "")
        if m := re.fullmatch(r"<([\d.]+)", lab):
            lo, hi = 0.0, float(m[1])
        elif m := re.fullmatch(r"([\d.]+)[–-]([\d.]+)", lab):
            lo, hi = float(m[1]), round(float(m[2]) + 0.01, 2)
        elif m := re.fullmatch(r"([\d.]+)≤", lab):
            lo, hi = float(m[1]), math.inf
        else:
            raise SystemExit(f"unparsed class label {lab!r}")
        cell = r[col]
        v = 0.0 if cell is None or cell in ("–", "-") else float(cell)
        if not 0 <= v <= 2e6:
            raise SystemExit(f"maize area {v} outside 0-2,000,000 ha")
        out.append((lo, hi, v))
    if len(out) < 10:
        raise SystemExit(f"only {len(out)} 2020 classes found")
    return out


def _sheet(*, path: Path, name: str) -> list[list[str | float | None]]:
    with zipfile.ZipFile(path) as z:
        shared = [
            "".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)
        ]
        book = ElementTree.fromstring(z.read("xl/workbook.xml"))
        rid = next(s.get(RID) for s in book.iterfind("m:sheets/m:sheet", NS) if s.get("name") == name)
        rels = ElementTree.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target", "") for r in rels if r.get("Id") == rid).lstrip("/").removeprefix("xl/")
        sheet = ElementTree.fromstring(z.read(f"xl/{target}"))
    rows = []
    for row in sheet.iterfind("m:sheetData/m:row", NS):
        cells: dict[int, str | float | None] = {}
        for c in row.iterfind("m:c", NS):
            col = _col(ref=re.sub(r"\d", "", c.get("r", "")))
            v = c.find("m:v", NS)
            inline = c.find("m:is", NS)
            if c.get("t") == "s" and v is not None:
                cells[col] = shared[int(v.text or "0")]
            elif inline is not None:
                cells[col] = "".join(t.text or "" for t in inline.iter(f"{{{NS['m']}}}t"))
            elif v is not None and v.text is not None:
                cells[col] = v.text if c.get("t") == "str" else float(v.text)
        rows.append([cells.get(i) for i in range(max(cells, default=-1) + 1)])
    return rows


def _col(*, ref: str) -> int:
    n = 0
    for ch in ref:
        n = n * 26 + ord(ch) - 64
    return n - 1


def eurostat_2020() -> float:
    """Return Eurostat's 2020 Hungarian grain-maize area, ha."""
    doc = json.loads(_fetch(url=EUROSTAT, dest=Path("dl/eurostat_apro_cpsh1_hu_maize_2020.json")).read_text())
    (v,) = doc["value"].values()
    if not 100 <= float(v) <= 2000:
        raise SystemExit(f"Eurostat value {v} outside 100-2000 thousand ha")
    return float(v) * 1000


def main() -> None:
    """Print the control, the bound at each break-even share and loss, and the frozen verdict."""
    rows = classes()
    total, ref = sum(v for *_, v in rows), eurostat_2020()
    off = total / ref - 1
    print(f"KSH table 5.8 maize 2020: {total:,.0f} ha; Eurostat C1500 2020: {ref:,.0f} ha; off {off:+.1%}")
    if abs(off) > VOID_OFF:
        print("void: table total more than 10% off Eurostat")
        return
    for loss in ("central", "low", "high"):
        for t in TS:
            a = area_at(t=t, loss=loss)
            below = sum(v for _lo, hi, v in rows if hi <= a)
            print(
                f"{loss} loss, f* {t}: break-even field {a:.1f} ha; maize on holdings with arable land under the"
                f" largest class edge <= it: {below / total:.1%} cannot pay (could pay at most {1 - below / total:.1%})"
            )
    a1 = area_at(t=1.0, loss="central")
    share = sum(v for _lo, hi, v in rows if hi <= a1) / total
    verdict = "most maize cannot pay in any mix of years" if share >= 0.5 else "not bounded"
    print(f"verdict (t = 1, central loss): {verdict} ({share:.1%})")


if __name__ == "__main__":
    main()
