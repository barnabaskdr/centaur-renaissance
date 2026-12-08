"""Parse the Ballabás-Pap-Pál archontology's House section (pdftotext -layout) into seat, term, member and party rows.
Usage: house_archontology.py ARCH_TXT OUT_TSV. Each row is one mandate: county, district, term, start, end, member,
party."""

import csv
import re
import sys

ROW = re.compile(r"^\s*K\d{4}\s+\d{4}\s+(?:\((.*?)\s{2,})?(\d{4})\s+(\d{4}-\d{2}-\d{2})\s+(\S+)")


def main() -> None:
    """Write one row per mandate, keyed by the county and district headings above it."""
    with open(sys.argv[1]) as fh2:
        lines = fh2.read().splitlines()
    county, district, name, rows = "", "", "", []
    for i, line in enumerate(lines):
        nxt = next((x for x in lines[i + 1 : i + 4] if x.strip()), "")
        if re.match(r"^\S.*(vármegye|város|szék|vidék|kerület)\s*$", line) and "Sor ID" not in nxt:
            county = line.strip()
        elif line and not line[0].isspace() and not re.search(r"\s{3}|archontológiája|^\d+$", line.strip()):
            district = district + " " + line.strip() if line.startswith("(") else line.strip()
        elif m := ROW.match(line):
            rows.append(
                [county, district, m.group(2), m.group(3), m.group(4), name, "(" + m.group(1) if m.group(1) else ""]
            )
        elif rows and rows[-1][6].startswith("(") and re.match(r"^\s{10,}[^(]*\)\s*$", line):
            rows[-1][6] = rows[-1][6][1:] + " " + line.strip()[:-1]
        elif re.match(r"^\s{10,}\(.*\)\s*$", line) and rows and not rows[-1][6]:
            rows[-1][6] = line.strip()[1:-1]
        elif re.match(r"^\s{10,}\S", line) and not line.strip().startswith("("):
            name = line.strip()
    with open(sys.argv[2], "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["county", "district", "term", "start", "end", "member", "party"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
