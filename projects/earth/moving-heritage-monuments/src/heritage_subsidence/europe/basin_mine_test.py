"""Frozen basin-level mine test: one unit per mining-basin-scale group of STEADY flags, so a basin's many clusters count
once, tested against same-country controls by a country-stratified Mantel-Haenszel test. Frozen in probe.md
(2026-12-08) after the cluster-level test, whose per-cluster outcomes were read. Writes out/basin_mine.txt and
out/basin_mine_units.csv. Run from the probe folder."""

import numpy as np
import pandas as pd
import shapely
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
from scipy.stats import norm

from heritage_subsidence.europe import mine_proximity_test as cluster_test

BASIN_M, CLEAR_M, RADIUS_M = 20_000, 3_000, 2_000
SENSITIVITY_LINKS_M = (10_000, 50_000)
LEAVE_OUT = ("pl", "de", "gb")
DRAW, SEED, ALPHA = 10, 2027, 0.05
OUT = cluster_test.OUT


def basins(flags: pd.DataFrame, *, link_m: float) -> pd.DataFrame:
    """Join each country's flags within link_m (single linkage); place each basin at the member nearest its mean."""
    rows = []
    for cc, g in flags.groupby("country", sort=True):
        xy = cluster_test._xy(g["lat"].to_numpy(), lon=g["lon"].to_numpy())
        pairs = KDTree(xy).query_pairs(r=link_m, output_type="ndarray")
        adj = np.zeros((len(g), len(g)), dtype=bool)
        adj[pairs[:, 0], pairs[:, 1]] = True
        _, label = connected_components(adj, directed=False)
        for k in np.unique(label):
            m = xy[label == k]
            rep = m[np.argmin(np.hypot(*(m - m.mean(axis=0)).T))]
            rows.append({"country": cc, "x": rep[0], "y": rep[1], "members": len(m)})
    return pd.DataFrame(rows)


def controls(units: pd.DataFrame, *, register: pd.DataFrame, flagged: pd.DataFrame) -> pd.DataFrame:
    """Draw DRAW same-country register points per unit, at least CLEAR_M from every flag of that country."""
    rng = np.random.default_rng(SEED)
    rows = []
    for cc, u in units.groupby("country", sort=True):
        pool = register[register["country"] == cc]
        pxy = cluster_test._xy(pool["lat"].to_numpy(), lon=pool["lon"].to_numpy())
        fl = flagged[flagged["country"] == cc]
        d, _ = KDTree(cluster_test._xy(fl["lat"].to_numpy(), lon=fl["lon"].to_numpy())).query(pxy)
        pxy = pxy[d >= CLEAR_M]
        pick = rng.choice(len(pxy), size=min(DRAW * len(u), len(pxy)), replace=False)
        rows += [{"country": cc, "x": x, "y": y} for x, y in pxy[pick]]
    return pd.DataFrame(rows)


def mantel_haenszel(units: pd.DataFrame, *, ctrl: pd.DataFrame) -> tuple[float, float]:
    """Return the country-stratified Mantel-Haenszel odds ratio and its one-sided continuity-corrected p."""
    s_a = s_e = s_v = num = den = 0.0
    for cc, u in units.groupby("country"):
        c = ctrl[ctrl["country"] == cc]
        a, b, k, n = int(u["near"].sum()), len(u), int(c["near"].sum()), len(c)
        total, m1 = b + n, a + k
        if total < 2:
            continue
        s_a += a
        s_e += b * m1 / total
        s_v += b * n * m1 * (total - m1) / (total**2 * (total - 1))
        num += a * (n - k) / total
        den += (b - a) * k / total
    odds = num / den if den else float("inf")
    p = float(norm.sf((s_a - s_e - 0.5) / np.sqrt(s_v))) if s_v else 1.0
    return odds, p


def _scored(flags: pd.DataFrame, *, link_m: float, layer: np.ndarray, register: pd.DataFrame, flagged: pd.DataFrame):
    units = basins(flags, link_m=link_m)
    ctrl = controls(units, register=register, flagged=flagged)
    units["near"] = cluster_test._near(units[["x", "y"]].to_numpy(), layer=layer, radius=RADIUS_M)
    ctrl["near"] = cluster_test._near(ctrl[["x", "y"]].to_numpy(), layer=layer, radius=RADIUS_M)
    return units, ctrl


def _line(name: str, *, units: pd.DataFrame, ctrl: pd.DataFrame) -> tuple[str, float]:
    odds, p = mantel_haenszel(units, ctrl=ctrl)
    a, b, k, n = int(units["near"].sum()), len(units), int(ctrl["near"].sum()), len(ctrl)
    text = f"{name}: basins {a}/{b} ({a / b:.0%}), controls {k}/{n} ({k / n:.0%}), MH odds {odds:.2f}, p {p:.4g}"
    return text, p


def main() -> None:
    """Print the frozen verdict and its reported per-country rates and sensitivities."""
    vet = pd.read_csv(OUT / "europe_flag_vetting.csv")
    flags = vet[vet["verdict"] == "STEADY"]
    reg = pd.read_csv(OUT / "europe_monuments_relative.csv", usecols=lambda k: k in cluster_test.REG_COLS)
    flagged = reg[reg["flagged"]]
    register = reg[reg["rel"].notna() & ~reg["flagged"]]
    layer = np.concatenate([shapely.points(cluster_test._osm()), cluster_test._maus()])
    units, ctrl = _scored(flags, link_m=BASIN_M, layer=layer, register=register, flagged=flagged)
    lines = [f"STEADY flags {len(flags)} in {len(units)} basins (link {BASIN_M} m); controls seed {SEED}"]
    text, p = _line(f"VERDICT, {RADIUS_M} m, country-stratified Mantel-Haenszel", units=units, ctrl=ctrl)
    lines += [text, "MINE-LINKED" if p < ALPHA else "NOT LINKED", "reported, not the verdict:"]
    for cc, u in units.groupby("country", sort=True):
        c = ctrl[ctrl["country"] == cc]
        lines.append(f"  {cc}: basins {int(u['near'].sum())}/{len(u)}, controls {int(c['near'].sum())}/{len(c)}")
    for cc in LEAVE_OUT:
        keep_u, keep_c = units[units["country"] != cc], ctrl[ctrl["country"] != cc]
        lines.append(_line(f"  without {cc}", units=keep_u, ctrl=keep_c)[0])
    for link in SENSITIVITY_LINKS_M:
        u, c = _scored(flags, link_m=link, layer=layer, register=register, flagged=flagged)
        lines.append(_line(f"  link {link} m", units=u, ctrl=c)[0])
    units.to_csv(OUT / "basin_mine_units.csv", index=False)
    (OUT / "basin_mine.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
