"""Join the two contemporary 1896 lists to the press codes; post-hoc, asked for by the 2026-11-29 cold read.
TATAR: the districts in the results table of Tatárjárás Magyarországon 1896-ben (1897), ch. XII, which the
People's Party compiled because it alleged abuse there; SETON: the 1896 places in Seton-Watson, Corruption and
Reform in Hungary (1911), 10-11 n. 21, where troops intervened or blood was shed, from the Neue Freie Presse."""

import csv
from collections import Counter

from ballot_violence.analysis.nationality_margin_test import OUT

# Each list's spelling mapped to the coded district name; places outside the 21 counties are left out.
TATAR = {
    "Aranyos-Maróth": "Aranyosmarót", "Baranya-Szt-Lőrincz": "Szentlőrinc", "Igló": "Igló", "Kernyája": "Kernyája",
    "Kisvárda": "Kisvárda", "Kőszeg": "Kőszeg", "Lőcse": "Lőcse", "Lubló": "Lubló", "Németujvár": "Németújvár",
    "Pécsvárad": "Pécsvárad", "Pinczehely": "Pincehely", "Siklós": "Siklós", "Sopron": "Sopron",
    "Stubnya": "Stubnyafürdő", "Tata": "Tata",
}  # fmt: skip
SETON = {"Igló": "Igló", "Lőcse": "Lőcse", "Lubló": "Lubló", "Szabad-barand": "Szabadbáránd"}


def main() -> None:
    """Print each 1896 list's districts joined to their press codes."""
    state: dict[str, set[str]] = {}
    for r in csv.DictReader((OUT / "county_1896.tsv").open(), delimiter="\t"):
        state.setdefault(r["district"], set()).add(r["class"])
    flat = {d: "incident" if "incident" in c else "calm" if "calm" in c else "none" for d, c in state.items()}
    for name, places in (("Tatárjárás", TATAR), ("Seton-Watson", SETON)):
        listed = set(places.values())
        print(f"{name}: {len(listed)} sampled districts listed")
        for d in sorted(listed):
            print(f"  {d}: {flat[d]}")
        print(
            f"  listed {Counter(flat[d] for d in listed)}; "
            f"not listed {Counter(v for d, v in flat.items() if d not in listed)}"
        )


if __name__ == "__main__":
    main()
