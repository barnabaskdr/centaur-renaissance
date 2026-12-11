"""Run the referee refit of `docs/referee_refit_rule.md`: R1 Máramaros, R2 origin scan, R3 phase, source and censoring,
R4 county-clustered errors and bootstrap, R6 the village test three ways. R5 is hand work and is not run here.
Robustness checks on data already seen; the log is `out/referee_refit.log`.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.diffusion.referee_refit
"""

import csv
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from scipy import optimize, stats

from cholera_diffusion.diffusion.build_diffusion import hav
from cholera_diffusion.diffusion.fit_covariates import ols, report
from cholera_diffusion.registers.village_gradient import MONTHS, T1_PASS, T2_MIN, in_month

DAY0 = date(1872, 12, 1)
WINDOW = (date(1872, 9, 14), date(1873, 11, 1))
PHASE2 = date(1873, 4, 1)
GAZETTE = "Budapesti Közlöny Melléklapja"
CELL_MIN = 15
PERMS = 9_999
BOOTS = 4_999
SEED = 1873
LATE_DAYS = 7
VOID_SHARE = 0.20
FIRST_TERMS = ("kolera", "cholera", "kholera", "ázsiai")
AMENDED_TERMS = ("epemirigy", "epekór", "görcs-kolera", "choleratyph", "hányszék", "ditto")
GAVA_JARVANY = date(1873, 1, 1)


def _tsv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _point(row: dict) -> tuple[float, float]:
    return float(row["lat"]), float(row["lon"])


def county_refit(root: Path, *, raho: tuple[float, float], munkacs: tuple[float, float]) -> None:
    """R1: rerun the frozen county test with Máramaros dated 14 September 1872."""
    counties = yaml.safe_load((root / "data/gazette_counties.yaml").read_text())
    for c in counties:
        if c["county"] == "Máramaros":
            c["onset"] = date(1872, 9, 14)
    towns = yaml.safe_load((root / "data/gazette_towns.yaml").read_text())
    earliest: dict[str, date] = {}
    for t in towns:
        if t["onset"]:
            earliest[t["county"]] = min(t["onset"], earliest.get(t["county"], t["onset"]))
    pairs = [(c["onset"] - earliest[c["county"]]).days for c in counties if c["onset"] and c["county"] in earliest]
    late = sum(lag > LATE_DAYS for lag in pairs)
    print(f"R1 control: {late}/{len(pairs)} counties ({late / len(pairs):.0%}) late by more than {LATE_DAYS} days")
    geo = {(r["place"], r["county"]): r for r in _tsv(root / "out/county_seats.tsv") if r["status"] in ("ok", "hand")}
    rows = [
        ((c["onset"] - DAY0).days, _point(geo[(c["seat"], c["county"])]))
        for c in counties
        if c["onset"] and c["county"] != "Military Frontier" and (c["seat"], c["county"]) in geo
    ]
    day = np.array([d for d, _ in rows], dtype=float)
    for name, origin in (("Munkács (the frozen test)", munkacs), ("Rahó", raho)):
        km = np.array([hav(p, b=origin) for _, p in rows])
        fit = ols(day, x=km[:, None], labels=["km"])
        report(f"R1 county seats, day ~ km from {name}", rows=fit, n=len(day))
        if name.startswith("Munkács"):
            verdict = "PASS" if fit[1][1] > 0 and fit[1][2] < 0.05 else "FAIL"
            print(f"R1 verdict (amended county test): {verdict}")


def origin_scan(
    day: np.ndarray, *, points: list[tuple[float, float]], raho: tuple[float, float], munkacs: tuple[float, float]
) -> None:
    """R2: Spearman rho from Rahó and the permutation-corrected scan over every candidate origin."""
    origins = [*points, raho]
    dist = np.array([[hav(p, b=o) for p in points] for o in origins])
    z = np.array([stats.rankdata(d) for d in dist])
    z = (z - z.mean(axis=1, keepdims=True)) / z.std(axis=1, keepdims=True)
    r = stats.rankdata(day)
    r = (r - r.mean()) / r.std()
    observed = z @ r / len(r)
    rng = np.random.default_rng(SEED)
    perms = np.array([rng.permutation(r) for _ in range(PERMS)])
    scan_max = (perms @ z.T / len(r)).max(axis=1)
    best = int(observed.argmax())
    rho_raho, p_raho = stats.spearmanr(day, dist[-1])
    print(f"R2 Rahó rho {rho_raho:+.3f}, p={p_raho:.2e} (pre-set origin, uncorrected)")
    print(f"R2 largest rho over {len(origins)} origins {observed[best]:+.3f} at origin index {best}")
    rho_munkacs, _ = stats.spearmanr(day, [hav(p, b=munkacs) for p in points])
    for name, rho in (("largest", observed[best]), ("Rahó", observed[-1]), ("Munkács", rho_munkacs)):
        p = (1 + int((scan_max >= rho).sum())) / (PERMS + 1)
        print(f"R2 scan-corrected p for the {name} rho ({rho:+.3f}): {p:.4f}")


def cells(day: np.ndarray, *, km: np.ndarray, phase2: np.ndarray, gazette: np.ndarray) -> None:
    """R3: Spearman rho with km from Rahó within each phase, source and cell."""
    groups = {
        "phase 1": ~phase2,
        "phase 2": phase2,
        "gazette": gazette,
        "press": ~gazette,
        "phase 1 gazette": ~phase2 & gazette,
        "phase 1 press": ~phase2 & ~gazette,
        "phase 2 gazette": phase2 & gazette,
        "phase 2 press": phase2 & ~gazette,
    }
    for name, m in groups.items():
        n = int(m.sum())
        if n < CELL_MIN:
            print(f"R3 {name:<16} n={n:3d}  not tested (fewer than {CELL_MIN})")
            continue
        rho, p = stats.spearmanr(day[m], km[m])
        print(f"R3 {name:<16} n={n:3d}  rho {rho:+.3f}  p={p:.4f}")
    tested = [m for m in (phase2 & gazette, phase2 & ~gazette) if m.sum() >= CELL_MIN]
    holds = bool(tested) and all((s := stats.spearmanr(day[m], km[m]))[0] > 0 and s[1] < 0.05 for m in tested)
    print(f"R3 within the summer phase: {'HOLDS' if holds else 'DOES NOT HOLD'} ({len(tested)} source cells tested)")


def cox(t: np.ndarray, *, event: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """Fit a one-covariate Cox model with Breslow ties; return the hazard ratio, its 95% interval width and LR p."""

    def loglik(beta: float) -> float:
        eta = beta * x
        total = 0.0
        for time in np.unique(t[event]):
            dead = event & (t == time)
            total += eta[dead].sum() - dead.sum() * np.log(np.exp(eta[t >= time]).sum())
        return total

    fit = optimize.minimize_scalar(lambda b: -loglik(b), bounds=(-10, 10), method="bounded")
    lr = 2 * (loglik(fit.x) - loglik(0.0))
    h = 1e-4
    info = -(loglik(fit.x + h) - 2 * loglik(fit.x) + loglik(fit.x - h)) / h**2
    return float(np.exp(fit.x)), float(1.96 / np.sqrt(info)), float(stats.chi2.sf(lr, 1))


def censored(rows: list[dict], *, root: Path, raho: tuple[float, float], gazette: np.ndarray) -> None:
    """R3: time to onset from the window's opening, with unstruck chartered towns censored at its close."""
    unstruck = [r for r in _tsv(root / "out/refit_places.tsv") if r["place"] != "Rahó"]
    close = (WINDOW[1] - WINDOW[0]).days
    shift = (DAY0 - WINDOW[0]).days
    t_hit = np.array([float(r["day"]) + shift for r in rows])
    km_hit = np.array([hav(_point(r), b=raho) / 100 for r in rows])
    km_cen = np.array([hav(_point(r), b=raho) / 100 for r in unstruck])
    for name, keep in (("all 99 towns", np.ones(len(rows), bool)), ("gazette towns only", gazette)):
        t = np.concatenate([t_hit[keep], np.full(len(unstruck), close)])
        event = np.concatenate([np.ones(int(keep.sum()), bool), np.zeros(len(unstruck), bool)])
        x = np.concatenate([km_hit[keep], km_cen])
        hr, half, p = cox(t, event=event, x=x)
        lo, hi = hr * np.exp(-half), hr * np.exp(half)
        verdict = "HOLDS" if hr < 1 and p < 0.05 else "DOES NOT HOLD"
        print(
            f"R3 Cox, {name} + {len(unstruck)} censored: HR per 100 km {hr:.3f} [{lo:.3f}, {hi:.3f}], LR p={p:.2e}"
            f" -> {verdict}"
        )


def clustered(y: np.ndarray, *, x: np.ndarray, groups: np.ndarray, labels: list[str]) -> None:
    """R4: OLS with county-clustered (CR1) errors and a whole-county bootstrap interval for the first slope."""
    design = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    u = y - design @ beta
    bread = np.linalg.inv(design.T @ design)
    names = np.unique(groups)
    meat = sum(np.outer(s := design[groups == g].T @ u[groups == g], s) for g in names)
    n, k, g = len(y), design.shape[1], len(names)
    cov = bread @ meat @ bread * g / (g - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(cov))
    rng = np.random.default_rng(SEED)
    index = {name: np.flatnonzero(groups == name) for name in names}
    slopes = []
    for _ in range(BOOTS):
        take = np.concatenate([index[c] for c in rng.choice(names, size=g)])
        b, *_ = np.linalg.lstsq(design[take], y[take], rcond=None)
        slopes.append(b[1])
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    print(f"R4 {' + '.join(labels)} (n={n}, {g} counties)")
    for lab, b, s in zip(["intercept", *labels], beta, se, strict=True):
        print(f"    {lab:<14} {b:+9.3f}  clustered p={2 * stats.t.sf(abs(b / s), g - 1):.4f}")
    p = 2 * stats.t.sf(abs(beta[1] / se[1]), g - 1)
    robust = p < 0.05 and (lo > 0 or hi < 0)
    print(f"    {labels[0]} bootstrap 95% [{lo:+.3f}, {hi:+.3f}] -> {'ROBUST' if robust else 'NOT ROBUST'}")


def _first_frozen(cause: str) -> bool:
    c = cause.lower()
    if "(cholera)" in c:
        return True
    return any(w in c for w in FIRST_TERMS) and not any(a in c for a in AMENDED_TERMS)


def villages(root: Path) -> None:
    """R6: T1 and T2 of the register rule as first frozen, as amended, and with the pastor's entry."""
    record = {r["place"]: r for r in yaml.safe_load((root / "data/szabolcs_registers.yaml").read_text())}
    table = {t["place"]: t for t in _tsv(root / "out/szabolcs_villages.tsv")}
    undated = sorted(p for p in table if not _first_frozen(str(record[p]["cause"])))
    print(f"R6 undated under the first-frozen terms: {len(undated)} ({', '.join(undated)})")
    readings = {
        "as first frozen": ({p: t for p, t in table.items() if p not in undated}, {}),
        "as amended": (table, {}),
        "with the pastor's entry": (table, {"Gáva": GAVA_JARVANY}),
    }
    for name, (rows, override) in readings.items():
        onset = {p: override.get(p, date.fromisoformat(t["onset"])) for p, t in rows.items()}
        t1 = [p for p in onset if p in MONTHS]
        hits = [p for p in t1 if in_month(onset[p], month=MONTHS[p])]
        share = len(hits) / len(t1)
        passed = share >= T1_PASS
        print(f"R6 {name}: T1 {len(hits)}/{len(t1)} ({share:.1%}) {'PASS' if passed else 'FAIL'}")
        y = np.array([(onset[p] - DAY0).days for p in rows], dtype=float)
        x = np.array([[float(t["gc_km_seed"]), float(t["on_rail_1872"]), float(t["river"])] for t in rows.values()])
        status = "the claim" if passed and len(y) >= T2_MIN else "exploratory"
        fit = ols(y, x=x, labels=["gc_km_seed", "on_rail_1872", "river"])
        report(f"    T2 model A ({status})", rows=fit, n=len(y))
        if status == "the claim":
            print(f"    T2 {'PASS' if fit[1][1] > 0 and fit[1][2] < 0.05 else 'FAIL'}")


def main() -> int:
    """Run R1 to R4 and R6 and print every verdict."""
    root = Path.cwd()
    rows = _tsv(root / "out/diffusion_1873.tsv")
    paper = {r["place"]: r["paper"] for r in _tsv(root / "out/onsets_1873.tsv")}
    places = {r["place"]: r for r in _tsv(root / "out/places_1873.tsv")}
    raho = _point(next(r for r in _tsv(root / "out/refit_places.tsv") if r["place"] == "Rahó"))
    munkacs = _point(places["Munkács"])
    points = [_point(r) for r in rows]
    day = np.array([float(r["day"]) for r in rows])
    km = np.array([hav(p, b=raho) for p in points])
    onset = [date.fromisoformat(r["onset_date"]) for r in rows]
    phase2 = np.array([o >= PHASE2 for o in onset])
    gazette = np.array([paper[r["place"]] == GAZETTE for r in rows])
    print(f"towns {len(rows)}; gazette {int(gazette.sum())}; phase 2 {int(phase2.sum())}; Rahó at {raho}")
    county_refit(root, raho=raho, munkacs=munkacs)
    origin_scan(day, points=points, raho=raho, munkacs=munkacs)
    cells(day, km=km, phase2=phase2, gazette=gazette)
    censored(rows, root=root, raho=raho, gazette=gazette)
    groups = np.array([r["county"] for r in rows])
    rail = np.array([float(r["on_rail_1872"] == "1") for r in rows])
    river = np.array([float(bool(r["river"])) for r in rows])
    clustered(day, x=km[:, None], groups=groups, labels=["km_raho"])
    clustered(day, x=np.column_stack([km, rail, river]), groups=groups, labels=["km_raho", "on_rail_1872", "river"])
    villages(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
