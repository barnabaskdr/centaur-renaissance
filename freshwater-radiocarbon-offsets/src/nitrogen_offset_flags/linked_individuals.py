"""Count European human individuals after 500 CE with a radiocarbon age and a δ15N value on the same individual, in
CIMA's human table and IsoArcH's standard export, the kill criterion in probe.md. Both files were saved by hand.
Arguments: HAND_DIR, holding cima-humans-29.05.2021-csv.csv and isoarch/isoarch-export-2026-11-14.xlsx"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AFTER_CE, BEFORE_BP = 500, 1450  # 500 CE; IsoArcH rows without a CE date count by an uncalibrated age under 1450 BP
EUROPE = {"lat": (34, 72), "lon": (-25, 45)}
SAME_KM, SAME_BP = 2, 1  # one individual in both sources: sites within 2 km and radiocarbon ages within 1 year
TOOTH = re.compile(r"^(d?[MPCI]\d?|tooth|dentine?|enamel)\b", re.IGNORECASE)  # CIMA's Sampled_Element for teeth


def num(s: pd.Series) -> pd.Series:
    """Parse CIMA's decimal-comma numbers."""
    return pd.to_numeric(s.astype(str).str.replace(",", "."), errors="coerce")


def individuals(c: pd.DataFrame) -> pd.DataFrame:
    """Keep one CIMA row per site and individual, bone before tooth; a blank Individual_ID falls back to Sample_ID."""
    who = c["Individual_ID"].astype("string").fillna(c["Sample_ID"].astype("string"))
    tooth = c["Sampled_Element"].astype(str).str.match(TOOTH)
    c = c.assign(who=who, tooth=tooth).sort_values("tooth", kind="stable")
    return c[~c.duplicated(["Site_Name", "who"])].drop(columns=["who", "tooth"]).sort_index()


def cima(hand: Path) -> pd.DataFrame:
    """One row per CIMA site and individual with both values, dated after 500 CE at 95%."""
    c = pd.read_csv(hand / "cima-humans-29.05.2021-csv.csv", sep=";", low_memory=False, encoding="latin-1")
    c = c[c["Entry_ID"].notna()]  # the CSV pads to the spreadsheet row limit with empty rows
    c = c.assign(lat=num(c["Latitude"]), lon=num(c["Longitude"]), bp=num(c["C14"]), n15=num(c["d15N_Collagen"]))
    print(f"CIMA human rows {len(c)}; with a radiocarbon age {c['bp'].notna().sum()}")
    keep = c["bp"].notna() & c["n15"].notna() & (num(c["Min_Year_95_perc"]) >= AFTER_CE)
    keep &= c["lat"].between(*EUROPE["lat"]) & c["lon"].between(*EUROPE["lon"])
    b = individuals(c[keep])
    print(f"CIMA individuals {len(b)}; by country {b['Modern_Country'].value_counts().head(10).to_dict()}")
    return b


def isoarch(hand: Path) -> pd.DataFrame:
    """One row per IsoArcH hominin material with both values, in Europe and after 500 CE."""
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    m, s = x["Materials"], x["Samples"][["Sample identifier", "Material identifier"]]
    r = x["Radiocarbon measures"].merge(s, on="Sample identifier")
    o = x["Organic measures"]
    o = o[o["δ15N (‰air)"].notna()].merge(s, on="Sample identifier")
    age = r.groupby("Material identifier")["14C uncalibrated date"].apply(
        lambda v: pd.to_numeric(v, errors="coerce").min()
    )
    h = m[
        m["Material identifier"].isin(set(age.index) & set(o["Material identifier"]))
        & (m["Material type"] == "hominin")
    ]
    h = h.assign(bp=h["Material identifier"].map(age))
    lo = pd.to_numeric(h["Relative dating - lower limit"], errors="coerce")
    late = (h["bp"] < BEFORE_BP) | ((h["Relative dating timescale"] == "BCE/CE") & (lo >= AFTER_CE))
    eu = h["Latitude"].between(*EUROPE["lat"]) & h["Longitude"].between(*EUROPE["lon"])
    print(
        f"IsoArcH hominins with both values {len(h)}; in Europe {eu.sum()}; and after {AFTER_CE} CE {(eu & late).sum()}"
    )
    return h[eu & late]


def main() -> None:
    """Print the count of European humans after 500 CE with a radiocarbon age and δ15N."""
    hand = Path(sys.argv[1])
    b, h = cima(hand=hand), isoarch(hand=hand)
    same = 0
    for lat, lon, bp in zip(h["Latitude"], h["Longitude"], h["bp"], strict=True):
        km = np.hypot(b["lat"] - lat, (b["lon"] - lon) * np.cos(np.radians(lat))) * 111
        same += bool(((km < SAME_KM) & ((b["bp"] - bp).abs() <= SAME_BP)).any())
    print(f"in both {same}; combined individuals {len(b) + len(h) - same} (kill line: under 500)")


if __name__ == "__main__":
    main()
