"""Re-skim 2016H and 2016G DoubleMuon NanoAOD with the frozen displaced-pair skim unchanged but its pair-mass range
moved to 2-5 GeV, below every earlier scan's sidebands, for the displaced J/psi candle. Prints only file and pair
counts, so the low-mass spectrum stays unread; `low_mass_skim.py H|G [N]` runs N files at once."""

import sys
from pathlib import Path

from muon_pair_anomaly.skims import displaced_pair_skim as skim
from muon_pair_anomaly.skims import run2016g_displaced_skim as run_g

MASS = (2.0, 5.0)  # GeV: the candle window's sidebands with margin; 4-5 GeV overlaps the 4-90 GeV skim, never scanned


def main() -> None:
    """Skim one period into dl/data/skim_lowmass_2016<period>."""
    period = sys.argv[1]
    if period == "G":
        skim.FILES = run_g.FILES
    skim.MASS = MASS
    skim.OUT = Path(f"dl/data/skim_lowmass_2016{period}")
    sys.argv = sys.argv[1:]
    skim.main()


if __name__ == "__main__":
    main() if len(sys.argv) in (2, 3) and sys.argv[1] in ("H", "G") else sys.exit("usage: low_mass_skim.py H|G [N]")
