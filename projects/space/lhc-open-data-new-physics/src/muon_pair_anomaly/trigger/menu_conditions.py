"""Read the two displaced-scan trigger paths' conditions out of CMS's own 2016H trigger menus (CERN Open Data records
29072 and 29074-29080). The menus are CMSSW configuration files and are parsed as text, never run."""

import re
from pathlib import Path

MENUS = Path("dl/data/hlt_menus_2016H")
PATHS = ("HLT_DoubleMu23NoFiltersNoVtxDisplaced", "HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx")
FILTERS = re.compile(r"process\.(hltL3f\w+|hltTripleTrkMu\w+|hltSingleTrkMu\w+)")
KEYS = ("MinN", "MinPt", "MinDXYBeamSpot", "minN", "cut")  # muon count, pT in GeV, |dxy| to the beam spot in cm


def filter_settings(*, menu: str, name: str) -> dict[str, str]:
    """Return the count, momentum and impact-parameter settings of one filter module."""
    block = re.search(rf"\nprocess\.{name} = (.*?)\n\)", menu, re.DOTALL)
    found = {key: re.search(rf"\b{key} = cms\.\w+\( ([^)]*) \)", block[1]) for key in KEYS} if block else {}
    return {key: hit[1] for key, hit in found.items() if hit}


def main() -> None:
    """Print each menu's filters for both paths and whether its prescale table lists them."""
    for source in sorted(MENUS.glob("*.py")):
        menu = source.read_text(errors="replace")
        start = menu.index("process.PrescaleService = ")
        prescales = menu[start : menu.index("\nprocess.", start + 10)]
        print(source.name)
        for path in PATHS:
            line = re.search(rf"\nprocess\.({path}_v\d+) = cms\.Path\((.*)\)", menu)
            if line is None:
                print(f"  {path}: absent")
                continue
            print(f"  {line[1]}: in the prescale table {f'"{line[1]}"' in prescales}")
            for name in FILTERS.findall(line[2]):
                print(f"    {name}: {filter_settings(menu=menu, name=name)}")


if __name__ == "__main__":
    main()
