"""Quake-vs-flare test scored as frozen, but with each row's kind read from its own shard's plan: the frozen scorer
keyed kind by id, and 2013-11-07 14:15 is both an unconfirmed row and a quake, so one quiet score was filed as a quake.
Amendment of 2026-12-09 in probe.md; the rule, threshold and minimums are the frozen module's. Command: OUT_DIR."""

import json
import sys
from pathlib import Path

import yaml
from scipy.stats import mannwhitneyu

from sunquake_census.heldout.quake_vs_flare_test import ALPHA, MIN_QUAKES, MIN_UNCONFIRMED, T, _cp, _stat


def score(*, out: Path) -> None:
    """Print each row's D under its shard's own kind, the shares above the development line and the verdict."""
    d: dict[str, list[float]] = {"quake": [], "unconfirmed": []}
    for sub in sorted(out.glob("s*")):
        rows = yaml.safe_load((sub / "data/h1/plan.yaml").read_text())["events"]
        maps = {m.stem.split("_", 1)[1]: m for m in (sub / "maps").glob("*.npz")}
        for row, ln in zip(rows, (sub / "blind.jsonl").read_text().splitlines(), strict=True):
            r = json.loads(ln)
            if r["id"] != row["id"]:
                raise ValueError(f"{sub}: blind.jsonl row {r['id']} against plan row {row['id']}")
            keys = [r.get(w, {}).get("onset", "").replace(":", "") for w in ("flare", "null")]
            if all(r.get(w, {}).get("status") == "scored" for w in ("flare", "null")) and all(x in maps for x in keys):
                v = _stat(maps[keys[0]]) - _stat(maps[keys[1]])
                d[row["kind"]].append(v)
                print(f"{row['kind']:11s} {r['id']} {sub.name} D {v:+.3f}")
    q, u = d["quake"], d["unconfirmed"]
    print(f"scored quakes {len(q)}, unconfirmed {len(u)}")
    print(
        f"D > {T:.3f}: quakes {_cp(sum(v > T for v in q), n=len(q))}, unconfirmed {_cp(sum(v > T for v in u), n=len(u))}"
    )
    if len(q) < MIN_QUAKES or len(u) < MIN_UNCONFIRMED:
        print("verdict: inconclusive (too few scored rows)")
        return
    p = float(mannwhitneyu(q, u, alternative="greater").pvalue)
    print(f"Mann-Whitney U, quakes above unconfirmed: p {p:.4f}")
    print(f"verdict: {'pass' if p < ALPHA else 'fail'}")


if __name__ == "__main__":
    score(out=Path(sys.argv[1]))
