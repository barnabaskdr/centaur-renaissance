"""Apply the frozen wider-baseline rule in probe.md: humans with no herbivore baseline within the 10 km of
near_baseline_flags.py get one from every herbivore within WIDE_KM, scored by that module's excess and flag line.
Controls first (Shamanka II and the Lake Mývatn humans, on the wide baseline), then the European after-500-CE humans.
Arguments: HAND_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nitrogen_offset_flags.linked_individuals import SAME_BP, SAME_KM, cima, isoarch
from nitrogen_offset_flags.near_baseline_flags import FLAG_PERMIL, STEP, excess, herbivores, organic

WIDE_KM, WIDE_MIN = 100, 5
MYVATN = ((65.3, 65.9), (-17.5, -16.5))  # lat, lon box around Lake Mývatn
CONTROL_MIN, CONTROL_SHARE = 10, 0.5


def wide(h: pd.DataFrame, *, herb: pd.DataFrame) -> pd.Series:
    """Human δ15N minus (median herbivore δ15N within WIDE_KM + STEP); NaN with fewer than WIDE_MIN herbivores."""
    out = []
    for lat, lon, n in zip(h["lat"], h["lon"], h["n15"], strict=True):
        km = np.hypot(herb["lat"] - lat, (herb["lon"] - lon) * np.cos(np.radians(lat))) * 111
        near = herb["n15"][km <= WIDE_KM]
        out.append(n - near.median() - STEP if len(near) >= WIDE_MIN else np.nan)
    return pd.Series(out, index=h.index)


def control(name: str, *, e: pd.Series) -> bool:
    """Print one control's coverage and flags; return whether it passes (VOID counts as not passing)."""
    ok = e.dropna()
    flagged = int((ok >= FLAG_PERMIL).sum())
    if len(ok) < CONTROL_MIN:
        print(f"{name}: VOID ({len(ok)} with a wide baseline, under {CONTROL_MIN})")
        return False
    verdict = flagged >= CONTROL_SHARE * len(ok)
    print(f"{name}: {'PASS' if verdict else 'FAIL'} ({flagged} of {len(ok)} flagged, median {ok.median():+.2f} ‰)")
    return verdict


def main() -> None:
    """Print the wide-baseline rule's flags on the controls and then on the European humans."""
    hand = Path(sys.argv[1])
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    herb = herbivores(hand=hand, x=x)
    n15 = organic(x=x)
    dated = set(x["Radiocarbon measures"].merge(x["Samples"], on="Sample identifier")["Material identifier"])
    m = x["Materials"]
    hom = m[(m["Material type"] == "hominin") & m["Material identifier"].isin(dated)]
    hom = pd.DataFrame({"lat": hom["Latitude"], "lon": hom["Longitude"], "site": hom["Location name"],
                        "n15": hom["Material identifier"].map(n15)}).dropna()  # fmt: skip
    b = cima(hand=hand).rename(columns={"Site_Name": "site", "Modern_Country": "country"})
    (la0, la1), (lo0, lo1) = MYVATN
    myv = b[b["lat"].between(la0, la1) & b["lon"].between(lo0, lo1)]
    passed = [
        control(name="Shamanka II", e=wide(h=hom[hom["site"] == "Shamanka II"], herb=herb)),
        control(name="Lake Mývatn", e=wide(h=myv, herb=herb)),
    ]
    if not all(passed):
        print("controls: not both passed; the target is not flagged")
        return
    i = isoarch(hand=hand)
    i = pd.DataFrame({"lat": i["Latitude"], "lon": i["Longitude"], "bp": i["bp"], "site": i["Location name"],
                      "n15": i["Material identifier"].map(n15)}).dropna().assign(country="(IsoArcH)")  # fmt: skip
    dup = [
        bool(((np.hypot(b["lat"] - la, (b["lon"] - lo) * np.cos(np.radians(la))) * 111 < SAME_KM)
              & ((b["bp"] - bp).abs() <= SAME_BP)).any())
        for la, lo, bp in zip(i["lat"], i["lon"], i["bp"], strict=True)
    ]  # fmt: skip
    cols = ["lat", "lon", "n15", "site", "country"]
    target = pd.concat([b[cols], i[~np.array(dup, bool)][cols]], ignore_index=True)
    far = target[excess(h=target, herb=herb).isna()]
    e = wide(h=far, herb=herb)
    ok = e.dropna()
    print(f"without a 10 km baseline: {len(far)}; with a {WIDE_KM} km one: {len(ok)}; "
          f"flagged {(ok >= FLAG_PERMIL).sum()} (median {ok.median():+.2f} ‰)")  # fmt: skip
    hit = far.loc[ok[ok >= FLAG_PERMIL].index].assign(e=ok)
    for (c, s), g in hit.groupby(["country", "site"]):
        print(f"  {c} | {s}: {len(g)} flagged, excess {g['e'].min():+.1f} to {g['e'].max():+.1f} ‰")


if __name__ == "__main__":
    main()
