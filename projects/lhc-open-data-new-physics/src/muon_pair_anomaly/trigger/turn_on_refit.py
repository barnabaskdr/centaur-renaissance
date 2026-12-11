"""Window and turn-on test, frozen in docs/window_turnon_rule.md: the dimuon-path turn-on measured by Z tag-and-probe
in SingleMuon 2016H, folded into the quintic sideband fit of displaced window 8 (four samples) and jet-pair window 10,
and each logged best row rescaled by the ratio of the turn-on background to the plain one."""

import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from muon_pair_anomaly.search import cathode
from muon_pair_anomaly.search import displaced_scan as scan
from muon_pair_anomaly.search import jet_pair_scan as jet
from muon_pair_anomaly.search import upsilon_diagnosis as diag

TP = Path("dl/data/skim_tagprobe_2016H")
OUT = Path("out/turn_on")
PATHS = {"or": ["HLT_DoubleMu23NoFiltersNoVtxDisplaced", "HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx"]}
PATHS["trkmu"] = PATHS["or"][1:]
TAG_PT, TAG_ISO, Z_MASS = 27.0, 0.15, (81.0, 101.0)  # GeV, relative isolation, GeV
EDGES = np.array([8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 35, 40, 50, 80, 200], dtype=float)  # probe pT, GeV
PLATEAU = 40.0  # GeV, probe pT above which the per-leg efficiency is taken as flat
MIN_PROBES, THIN = 50, (15.0, 30.0)  # fewer probes than this in a bin inside THIN (GeV) makes the test inconclusive
PASS_Z = 1.0  # every displaced sample's rescaled local Z must fall below this for sculpting to explain the excess
DISPLACED, JET = 8, 10  # window indices


def _mass(c: dict[str, np.ndarray]) -> np.ndarray:
    pt0, pt1 = c["mu0_pt"], c["mu1_pt"]
    return np.sqrt(
        np.maximum(2 * pt0 * pt1 * (np.cosh(c["mu0_eta"] - c["mu1_eta"]) - np.cos(c["mu0_phi"] - c["mu1_phi"])), 0)
    )


def turn_on(paths: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probe count, event efficiency per probe-pT bin and per-leg efficiency, from Z tag-and-probe pairs."""
    c = {k: np.asarray(v).astype(np.float64) for k, v in pq.read_table(TP).to_pydict().items()}
    z = (c["mu0_charge"] * c["mu1_charge"] < 0) & (_mass(c) > Z_MASS[0]) & (_mass(c) < Z_MASS[1])
    fired = np.zeros(len(z), dtype=bool)
    for p in paths:
        fired |= c[p].astype(bool)
    pt, hit = [], []
    for t, p in ((0, 1), (1, 0)):  # each muon in turn is the tag, so a pair with two good tags counts twice
        tag = z & (c[f"mu{t}_tightId"] > 0) & (c[f"mu{t}_pt"] > TAG_PT) & (c[f"mu{t}_pfRelIso04_all"] < TAG_ISO)
        tag &= np.abs(c[f"mu{t}_eta"]) < 2.4
        pt.append(c[f"mu{p}_pt"][tag])
        hit.append(fired[tag])
    pt, hit = np.concatenate(pt), np.concatenate(hit)
    n, _ = np.histogram(pt, EDGES)
    k, _ = np.histogram(pt[hit], EDGES)
    eff = np.divide(k, n, out=np.zeros(len(n)), where=n > 0)
    top = pt > PLATEAU
    leg = eff / np.sqrt(hit[top].mean())  # the tag sits on its plateau, so the event plateau is the leg plateau squared
    return n, eff, np.clip(leg, 1e-3, 1.0)


def _event_eff(c: dict[str, np.ndarray], *, leg: np.ndarray) -> np.ndarray:
    ix = [np.clip(np.searchsorted(EDGES, c[f"mu{i}_pt"], side="right") - 1, 0, len(leg) - 1) for i in (0, 1)]
    return leg[ix[0]] * leg[ix[1]]


def _ratio(m: np.ndarray, *, eff: np.ndarray, k: int, mask: tuple[float, float] | None) -> tuple[float, float, float]:
    sbl, sr, sbh = scan.windows()[k]
    cathode.set_windows(sbl, sr=sr, sbh=sbh, mask=mask)
    inside = (m > sbl[0]) & (m < sbh[1])
    m, eff = m[inside], eff[inside]
    plain, _ = cathode._sr_bkg(m)
    e = cathode._edges()
    n, _ = np.histogram(m, e)
    inv, _ = np.histogram(m, e, weights=1 / eff)
    b_true, _ = _weighted_bkg(m, w=1 / eff)
    mid = (e[1:] + e[:-1]) / 2
    in_sr = (mid > sr[0]) & (mid < sr[1])
    eps_sr = n[in_sr].sum() / inv[in_sr].sum()  # mean efficiency of the SR events, applied back to the true background
    return plain, b_true * eps_sr, b_true * eps_sr / plain


def _weighted_bkg(m: np.ndarray, *, w: np.ndarray) -> tuple[float, float]:
    # The fit takes counts, so scale weights to unit mean, fit, then scale back.
    scale = w.mean()
    rng = np.random.default_rng(cathode.SEED)
    reps = [cathode._sr_bkg(np.repeat(m, rng.poisson(w / scale)))[0] for _ in range(20)]
    return float(np.mean(reps)) * scale, float(np.std(reps)) * scale


def _disp(c: dict[str, np.ndarray], *, os_: bool) -> np.ndarray:
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = (c["os"] == os_) & (dphi < scan.DPHI_MAX)
    for key, lo in scan.CUTS.items():
        keep &= c[key] > lo
    return keep


def _logged() -> dict[str, tuple[int, float, float]]:
    rows = {}
    for sign in ("os", "ss"):
        line = next(x for x in Path(f"out/scan2_{sign}.log").read_text().splitlines() if x.startswith("window  8 "))
        if (hit := re.search(r": (\d+) vs ([\d.]+) \+- ([\d.]+), local", line)) is None:
            raise SystemExit(f"❌ out/scan2_{sign}.log window 8 line has no count: {line}")
        n, b, s = hit.groups()
        rows[f"2016H {sign}"] = (int(n), float(b), float(s))
        w = next(
            json.loads(x) for x in Path(f"out/run2016g/{sign}.jsonl").read_text().splitlines() if '"window": 8,' in x
        )
        _, n, b, s, _ = diag._best(w["rows"])
        rows[f"2016G {sign}"] = (n, b, s)
    w = next(
        json.loads(x) for x in (diag.OUT / "confirm_os_2016H.jsonl").read_text().splitlines() if '"window": 10,' in x
    )
    _, n, b, s, _ = diag._best(w["rows"])
    rows["jet 2016H os"] = (n, b, s)
    return rows


def main() -> None:
    """Measure both turn-ons, refit the five windows with them and print the frozen verdict."""
    OUT.mkdir(parents=True, exist_ok=True)
    legs, thin = {}, False
    for name, paths in PATHS.items():
        n, eff, leg = turn_on(paths)
        legs[name] = leg
        for lo, hi, ni, ei, li in zip(EDGES[:-1], EDGES[1:], n, eff, leg, strict=True):
            print(f"turn-on {name} probe pT {lo:.0f}-{hi:.0f} GeV: {ni} probes, event eff {ei:.3f}, leg eff {li:.3f}")
            thin |= THIN[0] <= lo < THIN[1] and ni < MIN_PROBES
    logged = _logged()
    out, zs = {}, {}
    for period in ("H", "G"):
        c = {k: np.asarray(v) for k, v in pq.read_table(f"dl/data/skim_disp2_2016{period}").to_pydict().items()}
        for sign in ("os", "ss"):
            keep = _disp(c, os_=sign == "os")
            sub = {k: v[keep] for k, v in c.items()}
            out[f"2016{period} {sign}"] = _ratio(
                sub["mass"], eff=_event_eff(sub, leg=legs["or"]), k=DISPLACED, mask=None
            )
    d = json.loads((diag.OUT / "choice.json").read_text())
    cj = {k: np.asarray(v) for k, v in pq.read_table("dl/data/skim_jet_2016H").to_pydict().items()}
    dphi = np.abs((cj["mu0_phi"] - cj["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = cj["trigger"] & cj["os"] & (dphi < scan.DPHI_MAX)
    for key, lo in jet.CUTS.items():
        keep &= cj[key] > lo
    sub = {k: v[keep] for k, v in cj.items()}
    mask = tuple(d["mask"]) if d["mask"] else None
    out["jet 2016H os"] = _ratio(sub["mass"], eff=_event_eff(sub, leg=legs["trkmu"]), k=JET, mask=mask)
    for key, (plain, turned, r) in out.items():
        n, b, s = logged[key]
        zs[key] = cathode._z(n, b=b * r, s=s * r)
        print(
            f"{key}: inclusive SR background {plain:.1f} plain, {turned:.1f} with turn-on (r {r:.3f}); best row "
            f"{n} vs {b:.1f} +- {s:.1f}, local Z {cathode._z(n, b=b, s=s):.2f} -> {n} vs {b * r:.1f}, Z {zs[key]:.2f}"
        )
    disp = [z for key, z in zs.items() if not key.startswith("jet")]
    call = "INCONCLUSIVE (thin probe bins)" if thin else ("PASS" if max(disp) < PASS_Z else "FAIL")
    print(f"verdict: {call}; largest displaced rescaled Z {max(disp):.2f}, line {PASS_Z}")
    (OUT / "verdict.json").write_text(json.dumps({"call": call, "z": zs, "ratio": {k: v[2] for k, v in out.items()}}))


if __name__ == "__main__":
    main()
