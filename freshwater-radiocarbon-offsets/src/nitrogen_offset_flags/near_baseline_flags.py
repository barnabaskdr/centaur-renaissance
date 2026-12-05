"""Apply the frozen offset rule in probe.md: each dated human's δ15N excess over its local herbivore baseline plus the
diet-to-collagen step, flagged at FLAG_PERMIL, first on the freshwater positive-control sites and then on the European
after-500-CE set linked_individuals.py counts. Herbivores come from CIMA's animal table and IsoArcH's animal materials.
Arguments: HAND_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nitrogen_offset_flags.linked_individuals import SAME_BP, SAME_KM, cima, isoarch, num

STEP = 6.0  # ‰, human diet-to-collagen δ15N spacing (O'Connell et al. 2012)
FLAG_PERMIL = 2.0  # ‰ of excess above herbivore baseline + STEP that marks a likely aquatic-protein offset
RADIUS_KM, MIN_HERB = 10, 3
HERB = {"bos", "ovis", "capra", "ovis/capra", "bovidae", "caprinae", "cervus", "cervidae", "capreolus", "dama",
        "alces", "rangifer", "equus", "bison", "lepus", "ammotragus", "saiga"}  # fmt: skip
CONTROL = ("Shamanka II", "Padina", "Vlasac", "Lepenski Vir", "Hajducka Vodenica", "Schela Cladovei")
CONTROL_MIN, CONTROL_SHARE = 10, 0.5  # void below 10 control individuals with a baseline; pass if half are flagged


def herbivores(hand: Path, *, x: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Latitude, longitude and δ15N of every herbivore bone collagen value in both sources."""
    a = pd.read_csv(hand / "cima-animals-29.05.2021-csv.csv", sep=";", low_memory=False, encoding="latin-1")
    a = a[a["Entry_ID"].notna() & (a["Trophic_Category"] == "Herbivorous")]
    c = pd.DataFrame({"lat": num(a["Latitude"]), "lon": num(a["Longitude"]), "n15": num(a["d15N_Collagen"])})
    m = x["Materials"]
    m = m[(m["Material type"] == "animal") & m["Taxon name"].astype(str).str.lower().str.split().str[0].isin(HERB)]
    n15 = organic(x=x)
    i = pd.DataFrame({"lat": m["Latitude"], "lon": m["Longitude"], "n15": m["Material identifier"].map(n15)})
    return pd.concat([c, i]).dropna()


def organic(x: dict[str, pd.DataFrame]) -> pd.Series:
    """Mean δ15N per IsoArcH material."""
    o = x["Organic measures"].merge(x["Samples"][["Sample identifier", "Material identifier"]], on="Sample identifier")
    return pd.to_numeric(o["δ15N (‰air)"], errors="coerce").groupby(o["Material identifier"]).mean().dropna()


def excess(h: pd.DataFrame, *, herb: pd.DataFrame) -> pd.Series:
    """Human δ15N minus (median herbivore δ15N within RADIUS_KM + STEP); NaN with fewer than MIN_HERB herbivores."""
    out = []
    for lat, lon, n in zip(h["lat"], h["lon"], h["n15"], strict=True):
        km = np.hypot(herb["lat"] - lat, (herb["lon"] - lon) * np.cos(np.radians(lat))) * 111
        near = herb["n15"][km <= RADIUS_KM]
        out.append(n - near.median() - STEP if len(near) >= MIN_HERB else np.nan)
    return pd.Series(out, index=h.index)


def report(name: str, *, e: pd.Series) -> int:
    """Print the baseline coverage and flag count for one set, and return the flag count."""
    ok = e.dropna()
    flagged = int((ok >= FLAG_PERMIL).sum())
    q = np.percentile(ok, [10, 50, 90]) if len(ok) else [np.nan] * 3
    print(f"{name}: {len(e)} individuals, {len(ok)} with a baseline, {flagged} flagged "
          f"(excess 10/50/90%: {q[0]:+.2f} {q[1]:+.2f} {q[2]:+.2f} ‰)")  # fmt: skip
    return flagged


def main() -> None:
    """Print the 10 km rule's flags on the control sites and then on the European set."""
    hand = Path(sys.argv[1])
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    herb = herbivores(hand=hand, x=x)
    print(f"herbivore values {len(herb)}")
    n15 = organic(x=x)
    dated = set(x["Radiocarbon measures"].merge(x["Samples"], on="Sample identifier")["Material identifier"])
    m = x["Materials"]
    hom = m[(m["Material type"] == "hominin") & m["Material identifier"].isin(dated)]
    hom = pd.DataFrame({"lat": hom["Latitude"], "lon": hom["Longitude"], "site": hom["Location name"],
                        "n15": hom["Material identifier"].map(n15)}).dropna()  # fmt: skip
    ctl = hom[hom["site"].isin(CONTROL)]
    e = excess(h=ctl, herb=herb)
    flagged, based = report(name="positive control", e=e), int(e.notna().sum())
    for s, g in e.groupby(ctl["site"]):
        print(f"  {s}: {g.notna().sum()} with a baseline, {(g >= FLAG_PERMIL).sum()} flagged")
    if based < CONTROL_MIN:
        print(f"control: VOID ({based} with a baseline, under {CONTROL_MIN})")
        return
    ok = flagged >= CONTROL_SHARE * based
    print(f"control: {'PASS' if ok else 'FAIL'} ({flagged} of {based} flagged, line {CONTROL_SHARE:.0%})")
    if not ok:
        return
    b = cima(hand=hand).rename(columns={"Site_Name": "site"})
    i = isoarch(hand=hand)
    i = pd.DataFrame({"lat": i["Latitude"], "lon": i["Longitude"], "bp": i["bp"],
                      "n15": i["Material identifier"].map(n15)}).dropna()  # fmt: skip
    dup = [
        bool(((np.hypot(b["lat"] - la, (b["lon"] - lo) * np.cos(np.radians(la))) * 111 < SAME_KM)
              & ((b["bp"] - bp).abs() <= SAME_BP)).any())
        for la, lo, bp in zip(i["lat"], i["lon"], i["bp"], strict=True)
    ]  # fmt: skip
    target = pd.concat([b[["lat", "lon", "n15"]], i[~np.array(dup, bool)][["lat", "lon", "n15"]]], ignore_index=True)
    report(name="European humans after 500 CE", e=excess(h=target, herb=herb))


if __name__ == "__main__":
    main()
