"""Print Europe's ranking and vetting totals from out/relative_eu.csv and out/europe_flag_vetting.csv into
out/europe_totals.txt. Run from the probe folder."""

from pathlib import Path

import pandas as pd


def main() -> None:
    """Write the ranked, flagged, expected and STEADY totals the note quotes."""
    ranked = pd.read_csv("out/relative_eu.csv")
    vetted = pd.read_csv("out/europe_flag_vetting.csv")
    steady = vetted[vetted["verdict"] == "STEADY"]
    lines = [
        f"ranked {ranked['with_rel'].sum()}",
        f"flagged {ranked['flagged'].sum()}",
        f"expected {ranked['expected'].sum():.0f}",
        f"steady {len(steady)} at {len(steady[['lat', 'lon']].drop_duplicates())} distinct spots",
    ]
    Path("out/europe_totals.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
