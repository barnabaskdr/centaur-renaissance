"""Two frozen follow-ups to the basin-level mine test (probe.md, 2026-12-08): the same basins against controls 3-30 km
from each basin, stratified by basin; and a held-out tier of near-threshold sinkers more than 20 km from every flag,
where no cause was looked up, against same-country controls. Writes out/local_heldout_mine.txt and
out/heldout_tier_units.csv. Run from the probe folder."""

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import KDTree

from heritage_subsidence.europe import basin_mine_test as basin_test
from heritage_subsidence.europe import mine_proximity_test as cluster_test

LOCAL_MIN_M, LOCAL_MAX_M, CLEAR_M, RADIUS_M, BASIN_M = 3_000, 30_000, 3_000, 2_000, 20_000
TIER_PCT, HELD_OUT_M = 0.5, 20_000
DRAW, ALPHA = 10, 0.05
LOCAL_SEED, TIER_SEED = 2028, 2029
OUT = cluster_test.OUT


def _xy(df: pd.DataFrame) -> np.ndarray:
    return cluster_test._xy(df["lat"].to_numpy(), lon=df["lon"].to_numpy())


def local_controls(units: pd.DataFrame, *, register: pd.DataFrame, flagged: pd.DataFrame) -> pd.DataFrame:
    """Draw up to DRAW same-country register points 3-30 km from each basin, at least CLEAR_M from every flag."""
    rng = np.random.default_rng(LOCAL_SEED)
    rows = []
    for cc, u in units.groupby("country", sort=True):
        pool = register[register["country"] == cc]
        pxy = _xy(pool)
        d, _ = KDTree(_xy(flagged[flagged["country"] == cc])).query(pxy)
        pxy = pxy[d >= CLEAR_M]
        tree = KDTree(pxy)
        for key, (x, y) in zip(u.index, u[["x", "y"]].to_numpy(), strict=True):
            idx = np.array(tree.query_ball_point([x, y], r=LOCAL_MAX_M), dtype=int)
            idx = idx[np.hypot(*(pxy[idx] - [x, y]).T) >= LOCAL_MIN_M] if len(idx) else idx
            pick = rng.choice(idx, size=min(DRAW, len(idx)), replace=False) if len(idx) else idx
            rows += [{"stratum": key, "x": px, "y": py} for px, py in pxy[pick]]
    return pd.DataFrame(rows)


def country_controls(units: pd.DataFrame, *, register: pd.DataFrame, avoid: pd.DataFrame) -> pd.DataFrame:
    """Draw DRAW same-country register points per unit, at least CLEAR_M from every avoided point of that country."""
    rng = np.random.default_rng(TIER_SEED)
    rows = []
    for cc, u in units.groupby("country", sort=True):
        pxy = _xy(register[register["country"] == cc])
        d, _ = KDTree(_xy(avoid[avoid["country"] == cc])).query(pxy)
        pxy = pxy[d >= CLEAR_M]
        pick = rng.choice(len(pxy), size=min(DRAW * len(u), len(pxy)), replace=False)
        rows += [{"country": cc, "x": x, "y": y} for x, y in pxy[pick]]
    return pd.DataFrame(rows)


def heldout_tier(reg: pd.DataFrame) -> pd.DataFrame:
    """Return unflagged monuments in their country's lowest TIER_PCT of velocity, HELD_OUT_M from every flag."""
    has = reg[reg["rel"].notna()]
    cut = has.groupby("country")["rel"].transform(lambda r: np.percentile(r, TIER_PCT))
    tier = has[(has["rel"] < cut) & ~has["flagged"]]
    d, _ = KDTree(_xy(reg[reg["flagged"]])).query(_xy(tier))
    return tier[d > HELD_OUT_M]


def _by_basin(name: str, *, units: pd.DataFrame, ctrl: pd.DataFrame) -> tuple[str, float]:
    # basin_test.mantel_haenszel stratifies on a column named country, so relabel each row with its basin.
    return _report(name, units=units.assign(country=units["stratum"]), ctrl=ctrl.assign(country=ctrl["stratum"]))


def _report(name: str, *, units: pd.DataFrame, ctrl: pd.DataFrame) -> tuple[str, float]:
    odds, p = basin_test.mantel_haenszel(units, ctrl=ctrl)
    a, b, k, n = int(units["near"].sum()), len(units), int(ctrl["near"].sum()), len(ctrl)
    return f"{name}: units {a}/{b} ({a / b:.0%}), controls {k}/{n} ({k / n:.0%}), MH odds {odds:.2f}, p {p:.4g}", p


def main() -> None:
    """Print both frozen verdicts and their reported sensitivities."""
    vet = pd.read_csv(OUT / "europe_flag_vetting.csv")
    flags = vet[vet["verdict"] == "STEADY"]
    reg = pd.read_csv(OUT / "europe_monuments_relative.csv", usecols=lambda k: k in cluster_test.REG_COLS)
    flagged = reg[reg["flagged"]]
    register = reg[reg["rel"].notna() & ~reg["flagged"]]
    layer = np.concatenate([shapely.points(cluster_test._osm()), cluster_test._maus()])

    def near(df: pd.DataFrame) -> np.ndarray:
        return cluster_test._near(df[["x", "y"]].to_numpy(), layer=layer, radius=RADIUS_M)

    units = basin_test.basins(flags, link_m=BASIN_M)
    units["stratum"], units["near"] = units.index, near(units)
    ctrl = local_controls(units, register=register, flagged=flagged)
    ctrl["near"] = near(ctrl)
    kept = units[units["stratum"].isin(ctrl["stratum"])]
    lines = [f"TEST A, basins {len(units)}, {len(kept)} with local controls; controls seed {LOCAL_SEED}"]
    text, p = _by_basin("VERDICT A, 3-30 km controls, basin-stratified MH", units=kept, ctrl=ctrl)
    lines += [text, "MINE-LINKED" if p < ALPHA else "NOT LINKED", "reported, not the verdict:"]
    for cc in basin_test.LEAVE_OUT:
        u = kept[kept["country"] != cc]
        lines.append(_by_basin(f"  without {cc}", units=u, ctrl=ctrl[ctrl["stratum"].isin(u["stratum"])])[0])

    tier = heldout_tier(reg)
    t_units = basin_test.basins(tier, link_m=BASIN_M)
    t_units["near"] = near(t_units)
    t_ctrl = country_controls(
        t_units, register=register[~register["qid"].isin(tier["qid"])], avoid=pd.concat([flagged, tier])
    )
    t_ctrl["near"] = near(t_ctrl)
    lines.append(f"TEST B, held-out tier {len(tier)} monuments in {len(t_units)} basins; controls seed {TIER_SEED}")
    text, p = _report("VERDICT B, same-country controls, country-stratified MH", units=t_units, ctrl=t_ctrl)
    lines += [text, "MINE-LINKED" if p < ALPHA else "NOT LINKED", "reported, not the verdict:"]
    for cc, u in t_units.groupby("country", sort=True):
        c = t_ctrl[t_ctrl["country"] == cc]
        lines.append(f"  {cc}: basins {int(u['near'].sum())}/{len(u)}, controls {int(c['near'].sum())}/{len(c)}")
    t_units.to_csv(OUT / "heldout_tier_units.csv", index=False)
    (OUT / "local_heldout_mine.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
