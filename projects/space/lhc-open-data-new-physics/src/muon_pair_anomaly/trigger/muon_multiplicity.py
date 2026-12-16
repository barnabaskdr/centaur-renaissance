"""Count the muons behind the track-muon trigger: its firing rate in events with two or with three or more muons that
passed an isolated dimuon trigger (first 2016H DoubleMuon file, read over HTTPS), and the share of the displaced scan's
selected pairs, in data and in the two simulated benchmarks, that only this trigger let in."""

from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import uproot
from uproot.source.http import HTTPSource

from muon_pair_anomaly.search import displaced_scan as scan
from muon_pair_anomaly.skims import displaced_pair_skim as skim

DISPLACED, TRACK = skim.TRIGGERS
REFERENCE = "HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ"
EVENTS = 1_500_000
LEADING_PT = 20.0  # GeV, above the track-muon path's 15 GeV leg
LEG_PT = 5.5  # GeV, above its two 5 GeV legs
TIGHT_PT = (10.0, 15.0)  # GeV, third-muon floors for the plateau that a prescale would cap
RUN_MIN = 30  # events for a per-run rate to be printed
WINDOWS = ((9.0, 50.2), (17.3, 20.4))  # GeV, the scan's range and its near-2-sigma window
SKIMS = {
    "2016H": Path("dl/data/skim_disp2_2016H"),
    "2016G": Path("dl/data/skim_disp2_2016G"),
    "simulated mH125 mX20": Path("dl/data/signal_skim/mh125_mx20.parquet"),
    "simulated mH200 mX50": Path("dl/data/signal_skim/mh200_mx50.parquet"),
}


def _multiplicity() -> None:
    url = skim.FILES.read_text().split("\n")[0].split()[0]
    branches = ["run", "Muon_pt", "Muon_looseId", "Muon_tightId", TRACK, DISPLACED, REFERENCE]
    with uproot.open(url, timeout=120, handler=HTTPSource) as f:
        ev = f["Events"].arrays(branches, entry_stop=EVENTS, library="ak")
    print(f"{url}: first {len(ev)} events")
    for name in (TRACK, REFERENCE):
        n = ak.to_numpy(ak.sum(ev["Muon_pt"][ev[name]] > 4, axis=1))
        print(f"{name}: {len(n)} fired, {np.mean(n >= 3):.3f} with three or more muons above 4 GeV")
    ev = ev[ev[REFERENCE] & (ak.max(ev["Muon_pt"], axis=1) > LEADING_PT)]
    n = ak.sum((ev["Muon_pt"] > LEG_PT) & ev["Muon_looseId"], axis=1)
    for name, keep in (("exactly two", n == 2), ("three or more", n >= 3)):
        e = ev[keep]
        track, displaced = (np.mean(ak.to_numpy(e[path])) for path in (TRACK, DISPLACED))
        print(
            f"{name} loose muons above {LEG_PT} GeV, {REFERENCE} fired: {len(e)} events, "
            f"{TRACK} {track:.4f}, {DISPLACED} {displaced:.4f}"
        )
    for pt in TIGHT_PT:
        e = ev[ak.sum((ev["Muon_pt"] > pt) & ev["Muon_tightId"], axis=1) >= 3]
        run, fired = ak.to_numpy(e["run"]), ak.to_numpy(e[TRACK])
        rates = [fired[run == r].mean() for r in np.unique(run) if np.sum(run == r) > RUN_MIN]
        print(f"three tight muons above {pt} GeV: {len(e)} events, {TRACK} {fired.mean():.3f}, "
              f"by run {min(rates):.2f}-{max(rates):.2f} over {len(rates)} runs")  # fmt: skip


def _share(*, name: str, table: pa.Table) -> None:
    c = {k: np.asarray(v) for k, v in table.to_pydict().items()}
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = dphi < scan.DPHI_MAX
    for k, lo in scan.CUTS.items():
        keep &= c[k] > lo
    only = c["hlt1"] & ~c["hlt0"]
    for lo, hi in WINDOWS:
        for sign, os in (("opposite", c["os"]), ("same", ~c["os"])):
            s = keep & os & (c["mass"] > lo) & (c["mass"] < hi)
            if s.any():
                print(f"{name} {lo}-{hi} GeV {sign}-sign: {s.sum()} pairs, {only[s].mean():.3f} only by {TRACK}, "
                      f"{c['hlt0'][s].mean():.3f} by {DISPLACED}")  # fmt: skip


def main() -> None:
    """Print the trigger's rate by muon count, then each skim's share let in by this trigger alone."""
    _multiplicity()
    for name, path in SKIMS.items():
        _share(name=name, table=pq.read_table(path))


if __name__ == "__main__":
    main()
