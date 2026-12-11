"""Apply the frozen 10 km rule, unchanged, to NEENA's European humans after 500 CE with a radiocarbon age and δ15N that
are not already in the target set, with NEENA's herbivores added to the baseline tables (amendment of 7 December 2026
in probe.md). Arguments: HAND_DIR"""

import sys
from pathlib import Path

import pandas as pd

from nitrogen_offset_flags.linked_individuals import AFTER_CE, EUROPE, cima, isoarch, num
from nitrogen_offset_flags.near_baseline_flags import FLAG_PERMIL, excess, herbivores, organic, report
from nitrogen_offset_flags.neena_coverage import same_person


def main() -> None:
    """Print the rule's flags on NEENA's new humans, overall and per site."""
    hand = Path(sys.argv[1])
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    a = pd.read_csv(hand / "neena" / "neena_animals-v1.csv", low_memory=False)
    a = a[a["Trophic_Category"] == "Herbivorous"]
    nh = pd.DataFrame({"lat": num(a["Latitude"]), "lon": num(a["Longitude"]), "n15": num(a["d15N_Collagen"])})
    herb = pd.concat([herbivores(hand=hand, x=x), nh.dropna()])
    b, i = cima(hand=hand), isoarch(hand=hand)
    i = pd.DataFrame({"lat": i["Latitude"], "lon": i["Longitude"], "bp": i["bp"],
                      "n15": i["Material identifier"].map(organic(x=x))}).dropna()  # fmt: skip
    t = pd.concat([b[["lat", "lon", "bp"]], i[~same_person(i, b=b)][["lat", "lon", "bp"]]], ignore_index=True)
    h = pd.read_excel(hand / "neena" / "neena_humans-v1.xlsx")
    h = pd.DataFrame({"lat": num(h["Latitude"]), "lon": num(h["Longitude"]), "bp": num(h["14C"]),
                      "n15": num(h["δ15N Collagen"]), "after": num(h["Min. Year (95%)"]) >= AFTER_CE,
                      "site": h["Site Name"], "lab": h["14C lab ID"]})  # fmt: skip
    eu = h["lat"].between(*EUROPE["lat"]) & h["lon"].between(*EUROPE["lon"])
    new = h[eu & h["after"]].dropna(subset=["lat", "lon", "bp", "n15"])
    new = new[~same_person(new, b=t)]
    e = excess(h=new, herb=herb)
    report(name="NEENA humans after 500 CE", e=e)
    for s, g in e.groupby(new["site"]):
        print(f"  {s}: {len(g)} humans, {g.notna().sum()} with a baseline, {(g >= FLAG_PERMIL).sum()} flagged")
    for k in e[e >= FLAG_PERMIL].index:
        print(f"  flag: {new.at[k, 'site']} {new.at[k, 'lab']} {new.at[k, 'bp']:.0f} BP, excess {e[k]:+.2f} ‰")


if __name__ == "__main__":
    main()
