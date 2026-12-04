"""Run the frozen Gaia DR4 part of the cause battery (G1–G8 in probe.md) on 6733428488637673984 and its controls.

Reads the star's bulk rows (STAR dir) and whole DR4 region-B22320 files (REGION dir) for controls; every rule,
threshold and window is probe.md's "Cause battery" block. Usage: gaia_battery.py STAR_DIR REGION_DIR"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SOURCE = 6733428488637673984
MJD_OFFSET = 55197.0  # DR4 photometric obs_time is BJD(TCB) - 2455197.5
NS_PER_DAY = 86400e9  # epoch astrometry obs_time_tcb is TCB nanoseconds since J2010.0 (JD 2455197.5)
IN, INGRESS, EGRESS = (57845.0, 57915.0), (57825.0, 57845.0), (57915.0, 57935.0)
PRE_END, POST_START = 57800.0, 58000.0
RNG = np.random.default_rng(seed=20261203)


def _star(star: Path, *, product: str) -> pd.DataFrame:
    return pq.read_table(star / f"bulk_{product}.parquet").to_pandas()


def _region(region: Path, *, product: str, columns: list[str] | None = None) -> pd.DataFrame:
    parts = [pq.read_table(f, columns=columns).to_pandas() for f in sorted(region.glob(f"{product}_B22320_*.parquet"))]
    df = pd.concat(parts, ignore_index=True)
    return df[df.source_id != SOURCE]


def _phase(mjd: float) -> str:
    for name, (lo, hi) in (("in", IN), ("ingress", INGRESS), ("egress", EGRESS)):
        if lo <= mjd < hi:
            return name
    return "out"


def _pct(star: float, *, ctrl: np.ndarray, label: str, q: float = 99.0) -> bool:
    ctrl = ctrl[np.isfinite(ctrl)]
    if len(ctrl) < 20 or not np.isfinite(star):
        print(f"  {label}: star {star:.4g}; {len(ctrl)} usable controls, under 20 → untestable")
        return False
    cut = np.percentile(ctrl, q)
    rank = (ctrl < star).mean() * 100
    print(f"  {label}: star {star:.4g}; {len(ctrl)} controls, {q:g}th percentile {cut:.4g}; star at {rank:.1f}th")
    return bool(star > cut)


def _shape(y: np.ndarray, *, sig: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    idx = np.arange(len(y))
    coef, cov = np.polyfit(idx, y, deg=1, w=1 / sig, cov="unscaled")
    z = (y - np.polyval(coef, idx)) / sig
    return float(coef[0]), float(np.sqrt(cov[0, 0])), float(np.sum(z**2) / (len(y) - 2)), z


def g1_xp(star: Path, *, times: dict[int, float]) -> None:
    """G1: each transit's XP spectrum over the out-of-eclipse median; slope, structure and lines against normal ones."""
    xp, crowd, gs = (
        _star(star, product="XpEpochSpectrumGoldenSample"),
        _star(star, product="XpEpochCrowdingGoldenSample"),
        _star(star, product="GaiaSource"),
    )
    print("G1 XP epoch spectra (sample index rises with wavelength; negative slope = bluer than normal)")
    for band in ("bp", "rp"):
        mean_flux = float(gs[f"phot_{band}_mean_flux"].iloc[0])
        contam = crowd.set_index("transit_id")[
            [f"{band}_untreated_contaminating_flux", f"{band}_treated_contaminating_flux"]
        ]
        rows = xp[xp[f"{band}_pseudo_wavelength"].notna() & xp[f"{band}_flux"].notna()]
        waves = [np.asarray(w, dtype=float) for w in rows[f"{band}_pseudo_wavelength"]]
        # each transit's window sits a few samples off; keep the span every transit covers
        grid = np.arange(np.ceil(max(w[0] for w in waves)), np.floor(min(w[-1] for w in waves)) + 1)
        spectra, errors, phases, ids = [], [], [], []
        for (_, row), w in zip(rows.iterrows(), waves, strict=True):
            f, e = np.asarray(row[f"{band}_flux"], dtype=float), np.asarray(row[f"{band}_flux_error"], dtype=float)
            if not (np.isfinite(f).all() and np.isfinite(e).all()):
                continue
            spectra.append(np.interp(grid, w, f))
            errors.append(np.interp(grid, w, e))
            phases.append(_phase(times.get(int(row.transit_id), float(row[f"{band}_obs_time"]) + MJD_OFFSET)))
            ids.append(int(row.transit_id))
        spectra, errors, phases = np.array(spectra), np.array(errors), np.array(phases)
        out = phases == "out"
        ref = np.median(spectra[out], axis=0)
        live = ref > 0.05 * ref.max()  # samples carrying flux; the window edges are noise
        ratio, rel = (
            spectra[:, live] / ref[live],
            np.abs(errors[:, live] / np.where(spectra[:, live] > 0, spectra[:, live], np.nan)),
        )
        rel = np.nan_to_num(rel, nan=1.0)  # a non-positive in-window sample carries no shape information
        levels = np.median(ratio, axis=1)
        shape = np.log(np.clip(ratio / levels[:, None], 1e-3, None))
        # shape scatter between normal epochs beyond their own noise, added to each transit's own noise
        floor = np.sqrt(
            np.clip((1.4826 * np.median(np.abs(shape[out]), axis=0)) ** 2 - np.median(rel[out] ** 2, axis=0), 0, None)
        )
        scores = [_shape(shape[k], sig=np.sqrt(rel[k] ** 2 + floor**2 + 1e-8)) for k in range(len(shape))]
        slopes = np.array([sc[0] for sc in scores])
        chis = np.array([sc[2] for sc in scores])
        s_med = np.median(slopes[out])
        s_sd = 1.4826 * np.median(np.abs(slopes[out] - s_med))
        print(f" {band.upper()}: {out.sum()} out-of-eclipse, {(~out).sum()} eclipse-window transits, "
              f"{live.sum()} samples; "
              f"out-of-eclipse slope {s_med:+.4f} ± {s_sd:.4f}, chi2/dof max {chis[out].max():.2f}")  # fmt: skip
        for k in np.flatnonzero(~out):
            slope, slope_err, chi2, z = scores[k]
            dz = (slope - s_med) / np.hypot(slope_err, s_sd)
            colour = "grey" if abs(dz) < 3 else ("BLUER" if dz < 0 else "REDDER")
            structured = chi2 > max(chis[out].max(), 3.0)
            hot = np.flatnonzero(z > 4)
            line = [int(grid[live][i]) for i in hot if i + 1 in hot]
            c = contam.loc[ids[k]].to_numpy(dtype=float) if ids[k] in contam.index else np.array([np.nan])
            cfrac = np.nanmax(c) / (levels[k] * mean_flux) if np.isfinite(c).any() else float("nan")
            flag = " → CONTAMINATED" if cfrac > 0.1 else ""
            print(f"  {phases[k]:7s} transit {ids[k]}: flux {levels[k]:.4f} of normal; "
                  f"slope {slope:+.4f} ± {slope_err:.4f} ({dz:+.1f}σ) → {colour}; "
                  f"chi2/dof {chi2:.2f} → {'STRUCTURED' if structured else 'smooth'}; "
                  f"emission samples {line or 'none'}; contaminant/star {cfrac:.3g}{flag}")  # fmt: skip


def _al_design(psi: np.ndarray, *, pf: np.ndarray, t: np.ndarray) -> np.ndarray:
    s, c = np.sin(np.radians(psi)), np.cos(np.radians(psi))
    return np.c_[s, c, pf, s * t, c * t]


def _transit_al(ea: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in ea.iterrows():
        if r.centroid_pos_al is None or r.centroid_pos_error_al is None:
            continue
        pos = np.array([np.nan if v is None else v for v in r.centroid_pos_al], dtype=float)[1:]  # index 0 is SM
        err = np.array([np.nan if v is None else v for v in r.centroid_pos_error_al], dtype=float)[1:]
        # AF CCDs whatever AGIS decided; under 3 marks the stray SM-only windows (proc flag 560) far off
        use = np.isfinite(pos) & np.isfinite(err) & (err > 0)
        if use.sum() < 3:
            continue
        w = 1 / err[use] ** 2
        mean = float(np.sum(w * pos[use]) / w.sum())
        scatter = float(np.std(pos[use], ddof=1) / np.sqrt(use.sum()))
        times = np.array([np.nan if v is None else v for v in r.obs_time_tcb], dtype=float)
        rows.append((int(r.transit_id), np.nanmean(times) / NS_PER_DAY + MJD_OFFSET,
                     float(np.nanmean(np.asarray(r.scan_pos_angle, dtype=float))), float(r.parallax_factor_al),
                     mean, max(float(np.sqrt(1 / w.sum())), scatter), int(use.sum())))  # fmt: skip
    return pd.DataFrame(rows, columns=pd.Index(["transit_id", "mjd", "psi", "pf", "al", "err", "n"])).dropna()


@dataclass(frozen=True, slots=True)
class AlFit:
    a: np.ndarray
    t: np.ndarray
    res: np.ndarray
    tot: np.ndarray
    fit: np.ndarray
    jitter: float
    coef: np.ndarray
    flags: np.ndarray


def _al_fit(tr: pd.DataFrame) -> AlFit:
    t = (tr.mjd.to_numpy() - 57388.5) / 365.25  # years from J2016.0
    a = _al_design(tr.psi.to_numpy(), pf=tr.pf.to_numpy(), t=t)
    fit = np.array([_phase(m) == "out" for m in tr.mjd])
    y, e = tr.al.to_numpy(), tr.err.to_numpy()
    for _ in range(5):  # clip out-of-eclipse transits beyond 5 robust sigma, then refit
        coef, *_ = np.linalg.lstsq(a[fit] / e[fit, None], y[fit] / e[fit], rcond=None)
        res = y - a @ coef
        mad = 1.4826 * np.median(np.abs(res[fit]))
        keep = fit & (np.abs(res) <= max(5 * mad, 5 * np.median(e)))
        if keep.sum() == fit.sum():
            break
        fit = keep
    jitter = 0.0
    for _ in range(50):  # inflate by a jitter until the fitted transits' reduced chi2 is 1
        chi = np.sum(res[fit] ** 2 / (e[fit] ** 2 + jitter**2)) / (fit.sum() - 5)
        if chi <= 1.0:
            break
        jitter = float(np.sqrt(jitter**2 + np.median(e[fit] ** 2) * (chi - 1)))
    tot = np.sqrt(e**2 + jitter**2)
    window = np.array([_phase(m) != "out" for m in tr.mjd])
    return AlFit(a, t, res, tot, fit, jitter, coef, window & (np.abs(res) > 1.0))


def _window_stat(f: AlFit) -> float:
    z = np.abs(f.res) / f.tot
    return float(z[f.flags].max()) if f.flags.any() else 0.0


def g2_g3_astrometry(star: Path, *, region: Path, gs_region: pd.DataFrame, gs_star: pd.Series, ap_mass: float) -> None:
    """G2: eclipse-window AL offsets from the out-of-eclipse 5-parameter fit, against controls on the same scans."""
    tr = _transit_al(_star(star, product="EpochAstrometryGoldenSample"))
    f = _al_fit(tr)
    print(f"G2 epoch astrometry: {f.fit.sum()} fitted out-of-eclipse transits "
          f"({(~f.fit).sum()} clipped or in the window), "
          f"parallax {f.coef[2]:.3f} (catalogue {gs_star.parallax:.3f}), jitter {f.jitter:.3f} mas")  # fmt: skip
    for k in np.flatnonzero([_phase(m) != "out" for m in tr.mjd]):
        print(f"  {_phase(tr.mjd.iloc[k]):7s} MJD {tr.mjd.iloc[k]:.2f}: "
              f"AL residual {f.res[k]:+.3f} ± {f.tot[k]:.3f} mas "
              f"({f.res[k] / f.tot[k]:+.1f}σ, {tr.n.iloc[k]} CCDs)")  # fmt: skip
    ea = _region(region, product="EpochAstrometryGoldenSample")
    g = gs_region.set_index("source_id").phot_g_mean_mag
    ids = [sid for sid in ea.source_id.unique() if abs(g.get(sid, 99) - gs_star.phot_g_mean_mag) <= 1.0]
    stat, ctrl = _window_stat(f), []
    for sid in RNG.permutation(ids)[:500]:
        ctr = _transit_al(ea[ea.source_id == sid])
        if len(ctr) >= 15 and any(_phase(m) != "out" for m in ctr.mjd):
            ctrl.append(_window_stat(_al_fit(ctr)))
    p = (np.sum(np.array(ctrl) >= stat) + 1) / (len(ctrl) + 1)
    print(f"  largest eclipse-window |res|/σ among offsets over 1 mas: {stat:.1f}; "
          f"{len(ctrl)} controls (G ±1, same scans) "
          f"reach it with p {p:.3f} → {'OFFSET' if stat > 0 and p < 0.01 else 'no offset'}")  # fmt: skip
    ao, ton, tot_o, res_o = f.a[f.fit], f.t[f.fit], f.tot[f.fit], f.res[f.fit]
    plx = float(gs_star.parallax)
    print("G3 astrometric companion limits (95% of 300 random orbits detected at Δχ² > 11.8, dark companion)")
    base = np.sum((res_o / tot_o) ** 2)
    for period in (2.0, 5.0, 10.0, 20.0):
        for alpha in np.geomspace(0.01, 20, 60):
            hits = 0
            for _ in range(300):
                inc, om, w, t0 = (
                    np.arccos(RNG.uniform(-1, 1)),
                    RNG.uniform(0, 2 * np.pi),
                    RNG.uniform(0, 2 * np.pi),
                    RNG.uniform(0, period),
                )
                ph = 2 * np.pi * (ton - t0) / period
                ci = np.cos(inc)  # Thiele-Innes constants of a circular photocentre orbit of semi-major axis alpha
                big_a = alpha * (np.cos(w) * np.cos(om) - np.sin(w) * np.sin(om) * ci)
                big_b = alpha * (np.cos(w) * np.sin(om) + np.sin(w) * np.cos(om) * ci)
                big_f = alpha * (-np.sin(w) * np.cos(om) - np.cos(w) * np.sin(om) * ci)
                big_g = alpha * (-np.sin(w) * np.sin(om) + np.cos(w) * np.cos(om) * ci)
                dra = big_b * np.cos(ph) + big_g * np.sin(ph)
                dde = big_a * np.cos(ph) + big_f * np.sin(ph)
                sig = dra * ao[:, 0] + dde * ao[:, 1]
                yy = res_o + sig
                c2, *_ = np.linalg.lstsq(ao / tot_o[:, None], yy / tot_o, rcond=None)
                hits += np.sum(((yy - ao @ c2) / tot_o) ** 2) - base > 11.8
            if hits >= 285:
                a_au = (ap_mass * period**2) ** (1 / 3)
                m2 = alpha / (plx * a_au) * ap_mass  # photocentre ≈ M2/M_tot × a; first order in M2/M1
                print(f"  P {period:g} yr: α > {alpha:.3f} mas excluded, M2 ≳ {m2 / 9.546e-4:.1f} M_Jup ({m2:.3f} M☉)")
                break
        else:
            print(f"  P {period:g} yr: no α up to 20 mas reaches 95%")


def g4_rv(star: Path, *, region: Path, gs_region: pd.DataFrame, gs_star: pd.Series) -> None:
    """G4: epoch-RV scatter and trend against controls matched in G_RVS and Teff from the same region file."""
    cols = ["source_id", "rv_validity_flag", "radial_velocity", "radial_velocity_error", "obs_time_rv"]
    ctrl = _region(region, product="RvsEpochParametersSingle", columns=cols)
    st = _star(star, product="RvsEpochParametersSingle")[cols]

    def stats(df: pd.DataFrame) -> pd.DataFrame:
        df = df[df.rv_validity_flag & np.isfinite(df.radial_velocity) & (df.radial_velocity_error > 0)]
        out = []
        for sid, g in df.groupby("source_id"):
            if len(g) < 10:
                continue
            v, e, t = (
                g.radial_velocity.to_numpy(),
                g.radial_velocity_error.to_numpy(),
                g.obs_time_rv.to_numpy() / 365.25,
            )
            w = 1 / e**2
            chi = np.sum(w * (v - np.sum(w * v) / w.sum()) ** 2) / (len(v) - 1)
            p, cov = np.polyfit(t, v, deg=1, w=1 / e, cov="unscaled")
            out.append((sid, len(v), chi, abs(p[0]) / np.sqrt(cov[0, 0]), np.std(v), np.median(e)))
        return pd.DataFrame(out, columns=pd.Index(["source_id", "n", "chi2r", "trend_sig", "std", "med_err"]))

    s, c = stats(st), stats(ctrl).merge(gs_region[["source_id", "grvs_mag", "teff"]], on="source_id")
    if s.empty:
        print("G4 RV: the star has under 10 valid epoch RVs; untestable")
        return
    c = c[(np.abs(c.grvs_mag - gs_star.grvs_mag) <= 0.5) & (np.abs(c.teff - gs_star.teff) <= 300)]
    print(f"G4 epoch RVs: star {int(s.n.iloc[0])} valid epochs, std {s['std'].iloc[0]:.2f} km/s, "
          f"median error {s.med_err.iloc[0]:.2f}")  # fmt: skip
    var = _pct(float(s.chi2r.iloc[0]), ctrl=c.chi2r.to_numpy(), label="reduced chi2 about the mean")
    trend = _pct(float(s.trend_sig.iloc[0]), ctrl=c.trend_sig.to_numpy(), label="linear-trend significance")
    print(f"  → {'VARIABLE' if var else 'not variable'}; {'TREND' if trend else 'no trend'}")
    if len(c) < 20:
        return
    thr = float(np.percentile(c.chi2r, 99))
    g = _star(star, product="RvsEpochParametersSingle")
    g = g[g.rv_validity_flag & np.isfinite(g.radial_velocity) & (g.radial_velocity_error > 0)]
    t, e = g.obs_time_rv.to_numpy() / 365.25, g.radial_velocity_error.to_numpy()
    jit = max(float(s["std"].iloc[0]) ** 2 - float(np.mean(e**2)), 0.0)
    for period in (1.0, 3.0, 10.0, 30.0):
        for k_amp in np.geomspace(0.1, 50, 80):
            hits = 0
            for _ in range(300):
                v = k_amp * np.sin(2 * np.pi * t / period + RNG.uniform(0, 2 * np.pi)) + RNG.normal(
                    0, np.sqrt(e**2 + jit)
                )
                w = 1 / e**2
                hits += np.sum(w * (v - np.sum(w * v) / w.sum()) ** 2) / (len(v) - 1) > thr
            if hits >= 285:
                print(f"  P {period:g} yr: K > {k_amp:.2f} km/s would be flagged in 95% of phases")
                break
        else:
            print(f"  P {period:g} yr: no K up to 50 km/s is flagged in 95% of phases")


def g5_brightening(star: Path, *, region: Path, gs_region: pd.DataFrame, gs_star: pd.Series) -> None:
    """G5: post-event over pre-event median flux in G, BP and RP against matched controls."""
    cols = ["source_id", "g_obs_time", "g_flux", "bp_flux", "rp_flux"]

    def ratios(df: pd.DataFrame) -> pd.DataFrame:
        df = df.assign(mjd=df.g_obs_time + MJD_OFFSET)
        pre, post = df[df.mjd < PRE_END], df[df.mjd > POST_START]
        out = {}
        for band in ("g", "bp", "rp"):
            a = pre.groupby("source_id")[f"{band}_flux"].agg(["median", "count"])
            b = post.groupby("source_id")[f"{band}_flux"].agg(["median", "count"])
            j = a.join(b, lsuffix="_pre", rsuffix="_post", how="inner")
            j = j[(j.count_pre >= 10) & (j.count_post >= 10)]
            out[band] = j.median_post / j.median_pre - 1
        return pd.DataFrame(out).dropna()

    s = ratios(_star(star, product="EpochPhotometry")[cols])
    c = ratios(_region(region, product="EpochPhotometry", columns=cols)).reset_index().merge(
        gs_region[["source_id", "phot_g_mean_mag", "bp_rp", "ruwe"]], on="source_id")  # fmt: skip
    c = c[(np.abs(c.phot_g_mean_mag - gs_star.phot_g_mean_mag) <= 0.5) & (np.abs(c.bp_rp - gs_star.bp_rp) <= 0.2)]
    print("G5 post-event brightening (post MJD 58000 over pre MJD 57800 median flux, −1)")
    hits = {
        band: _pct(float(s[band].iloc[0]), ctrl=c[band].to_numpy(), label=band.upper()) for band in ("g", "bp", "rp")
    }
    clean = c[c.ruwe < 1.4]
    _pct(float(s.rp.iloc[0]), ctrl=clean.rp.to_numpy(), label="RP, controls with RUWE < 1.4")
    word = {True: "SIGNIFICANT", False: "not significant"}
    print(f"  → RP {word[hits['rp']]}, G {word[hits['g']]}; "
          f"BP/RP rise ratio {float(s.bp.iloc[0]) / float(s.rp.iloc[0]):.2f}")  # fmt: skip


def _central_snr(row: pd.Series) -> float:
    m = np.stack([np.asarray(x, dtype=float) for x in row.flux_map])
    e = np.stack([np.asarray(x, dtype=float) for x in row.flux_error_map])
    c = (m.shape[0] - 1) // 2
    box = (slice(c - 5, c + 7), slice(c - 5, c + 7))
    snr = np.where(e[box] > 0, np.abs(m[box]) / np.where(e[box] > 0, e[box], 1), 0)
    return float(snr.max())


def g6_blend(star: Path, *, region: Path, gs_region: pd.DataFrame, gs_star: pd.Series) -> None:
    """G6: residual-image central peak and image-parameter blend indicators against matched controls."""
    print("G6 blend and close-companion indicators")
    ri = _region(region, product="ResidualImage").merge(
        gs_region[["source_id", "phot_g_mean_mag", "bp_rp"]], on="source_id"
    )
    ri = ri[(np.abs(ri.phot_g_mean_mag - gs_star.phot_g_mean_mag) <= 0.5) & (np.abs(ri.bp_rp - gs_star.bp_rp) <= 0.3)]
    s_ri = _star(star, product="ResidualImage")
    flags = [
        _pct(
            _central_snr(s_ri.iloc[0]),
            ctrl=np.array([_central_snr(r) for _, r in ri.iterrows()]),
            label="residual-image central |S/N| peak",
        )
    ]
    m = gs_region[
        (np.abs(gs_region.phot_g_mean_mag - gs_star.phot_g_mean_mag) <= 0.5)
        & (np.abs(gs_region.bp_rp - gs_star.bp_rp) <= 0.3)
    ]
    for col in ("ruwe", "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude", "astrometric_excess_noise"):
        flags.append(_pct(float(gs_star[col]), ctrl=m[col].to_numpy(dtype=float), label=col))
    verdict = "BLEND/COMPANION INDICATED" if any(flags) else "no indicator above the 99th percentile"
    print(f"  → {verdict} ({sum(flags)} of 5)")


def g7_youth(star: Path, *, region: Path) -> None:
    """G7: Hα equivalent width and activity index against controls matched in Teff and log g."""
    print("G7 youth and activity")
    ap, em = _star(star, product="ApXp").iloc[0], _star(star, product="ApEmission").iloc[0]
    cap = _region(region, product="ApXp", columns=["source_id", "teff_gspphot", "logg_gspphot", "ew_espels_halpha"])
    cem = _region(region, product="ApEmission", columns=["source_id", "activityindex"]).merge(cap, on="source_id")

    def sel(df: pd.DataFrame) -> pd.DataFrame:
        return df[
            (np.abs(df.teff_gspphot - ap.teff_gspphot) <= 300) & (np.abs(df.logg_gspphot - ap.logg_gspphot) <= 0.3)
        ]

    h = sel(cap).ew_espels_halpha.to_numpy(dtype=float)
    h = h[np.isfinite(h)]
    if np.isfinite(ap.ew_espels_halpha) and len(h):
        lo, hi = np.percentile(h, [0.5, 99.5])
        print(f"  Hα EW: star {ap.ew_espels_halpha:.3f}; {len(h)} controls 0.5–99.5th {lo:.3f} to {hi:.3f} → "
              f"{'ANOMALOUS' if not lo <= ap.ew_espels_halpha <= hi else 'normal'}")  # fmt: skip
    else:
        print("  Hα EW: not published for the star or no controls")
    if np.isfinite(em.activityindex):
        _pct(float(em.activityindex), ctrl=sel(cem).activityindex.to_numpy(dtype=float), label="activity index")
    else:
        print("  activity index: not published")
    print(f"  ELS class {em.classlabel_espels}; P(T Tauri) {em.classprob_espels_ttauristar}, "
          f"P(Herbig) {em.classprob_espels_herbigstar}; FLAME age {ap.age_flame} "
          f"({ap.age_flame_lower}–{ap.age_flame_upper}) Gyr, evolstage {ap.evolstage_flame}")  # fmt: skip


def g8_nulls(star: Path) -> None:
    """G8: list the binary and variability tables that hold no row for the star."""
    empty = [
        ln.split()[1].rstrip(":")
        for f in star.glob("bulk_*.log")
        for ln in f.read_text().splitlines()
        if ln.startswith("❌")
    ]
    print(f"G8 tables with no row for the star ({len(empty)}): {', '.join(sorted(set(empty)))}")


def main() -> None:
    """Run G1–G8 in order and print each verdict by its frozen rule."""
    star, region = Path(sys.argv[1]), Path(sys.argv[2])
    gs_star = _star(star, product="GaiaSource").iloc[0]
    cols = ["source_id", "phot_g_mean_mag", "bp_rp", "grvs_mag", "teff", "ruwe", "parallax", "ipd_frac_multi_peak",
            "ipd_gof_harmonic_amplitude", "astrometric_excess_noise"]  # fmt: skip
    gs_region = _region(region, product="GaiaSource", columns=cols)
    ep = _star(star, product="EpochPhotometry")
    times = dict(zip(ep.transit_id.astype(int), ep.g_obs_time + MJD_OFFSET, strict=True))
    ap = _star(star, product="ApXp").iloc[0]
    g1_xp(star, times=times)
    g2_g3_astrometry(star, region=region, gs_region=gs_region, gs_star=gs_star, ap_mass=float(ap.mass_flame))
    g4_rv(star, region=region, gs_region=gs_region, gs_star=gs_star)
    g5_brightening(star, region=region, gs_region=gs_region, gs_star=gs_star)
    g6_blend(star, region=region, gs_region=gs_region, gs_star=gs_star)
    g7_youth(star, region=region)
    g8_nulls(star)


if __name__ == "__main__":
    main()
