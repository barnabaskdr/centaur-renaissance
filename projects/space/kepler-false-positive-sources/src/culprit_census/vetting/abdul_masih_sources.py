"""Compare the catalogue's culprits with the true sources Abdul-Masih et al. (2016) give for EB false positives.
Prints, for the catalogue and its 288 unflagged rows, how many hosts that table lists and how often its KIC true
source is our culprit. Usage: abdul_masih_sources.py AM_TABLE1_TSV CATALOGUE_CSV
"""

import csv
import sys

FLAGS = ("flag_leak", "flag_off_ephemeris", "flag_contradicted")


def _table(path: str) -> dict[int, int | None]:
    out = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0].strip().isdigit():
                out[int(parts[0])] = int(parts[1]) if parts[1].strip() else None
    return out


def _kic(culprit: str) -> int | None:
    return int(culprit[4:]) if culprit.startswith("kic-") else None


def main() -> None:
    """Print the tallies and each disagreement."""
    am = _table(sys.argv[1])
    with open(sys.argv[2], newline="") as fh:
        rows = list(csv.DictReader(fh))
    print(f"Abdul-Masih false positives {len(am)}; with a KIC true source {sum(v is not None for v in am.values())}")
    kept = [r for r in rows if all(r[f] in ("", "0", "False", "false") for f in FLAGS)]
    for name, group in (("catalogue", rows), ("unflagged", kept)):
        hosts = [r for r in group if int(r["kepid"]) in am]
        named = [r for r in hosts if am[int(r["kepid"])] is not None]
        same = [r for r in named if _kic(r["culprit"]) == am[int(r["kepid"])]]
        print(
            f"{name} {len(group)}: host listed {len(hosts)}; true source has a KIC {len(named)}, "
            f"our culprit {len(same)}, another star {len(named) - len(same)}; no KIC {len(hosts) - len(named)}"
        )
        if name == "unflagged":
            for r in named:
                if r not in same:
                    print(
                        f'  {r["koi"]} culprit {r["culprit"]} at {r["sep_arcsec"]}"; Abdul-Masih KIC {am[int(r["kepid"])]}'
                    )
            print(f"unflagged KOIs whose host the table does not list {len(group) - len(hosts)}")


if __name__ == "__main__":
    main()
