"""Tally the frozen quiet-window reading (docs/quiet_rule.md) and test it against the storms' site rate.

Reads `out/quiet/quiet_windows_read.tsv`; the storm counts (storms tested, storms gaining a site) come from the
catalogue's own result, passed on the command line. Prints the verdict on the fixed lines and a one-sided Fisher p.
"""

import argparse
import csv

from scipy.stats import fisher_exact

PASS_MAX = 1
FAIL_MIN = 4


def main() -> None:
    """Print the quiet-window tally, its verdict and the Fisher test against the storms."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--storms", type=int, required=True)
    ap.add_argument("--storm-sites", type=int, required=True)
    args = ap.parse_args()
    with open("out/quiet/quiet_windows_read.tsv", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    hits = [int(r["hits"]) for r in rows]
    sites = sum(r["site"] == "yes" for r in rows)
    if sites <= PASS_MAX:
        verdict = "pass"
    elif sites >= FAIL_MIN:
        verdict = "fail"
    else:
        verdict = "inconclusive"
    table = [[args.storm_sites, args.storms - args.storm_sites], [sites, len(rows) - sites]]
    _, p = fisher_exact(table, alternative="greater")
    print(
        f"windows {len(rows)} hits {sum(hits)} (min {min(hits)}, max {max(hits)}) windows<=4 hits {sum(h <= 4 for h in hits)}"
    )
    print(f"windows with a confirmed site {sites}: {verdict}")
    print(
        f"storms {args.storm_sites} of {args.storms} against quiet {sites} of {len(rows)}: one-sided Fisher p {p:.4f}"
    )


if __name__ == "__main__":
    main()
