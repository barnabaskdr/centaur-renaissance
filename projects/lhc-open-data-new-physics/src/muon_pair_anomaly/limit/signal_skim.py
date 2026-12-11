"""Skim the CMS open HTo2LongLivedTo2mu2jets UL16 NanoAODv9 samples (records 41335, 41337) with the pinned
displaced-pair skim, triggers and cuts unchanged (the golden-JSON filter passes every simulated event), into
dl/data/signal_skim/. Prints per sample the generated events, each trigger's firing share, the skim count, the count
after the scan's cuts and the dimuon mass quartiles of the selected opposite-sign pairs: simulation only, no data."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import uproot

from muon_pair_anomaly.search import displaced_scan as scan
from muon_pair_anomaly.skims import displaced_pair_skim as skim

SRC = Path("dl/data/signal")
OUT = Path("dl/data/signal_skim")
POINTS = {"MH-125_MFF-20_CTau-130mm": "mh125_mx20", "MH-200_MFF-50_CTau-200mm": "mh200_mx50"}
ALL_LUMIS = {"1": [[0, 2**31]]}  # simulation carries run 1; every lumi section counts


def selected(*, table: pa.Table) -> dict[str, np.ndarray]:
    """The scan's selection (cuts, delta phi, opposite sign) applied to a skim table, as columns."""
    c = {k: np.asarray(v) for k, v in table.to_pydict().items()}
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = c["os"] & (dphi < scan.DPHI_MAX)
    for k, lo in scan.CUTS.items():
        keep &= c[k] > lo
    return {k: v[keep] for k, v in c.items()}


def _point(*, tag: str, urls: list[str]) -> None:
    gen, fired, parts = 0, np.zeros(len(skim.TRIGGERS) + 1), []
    for url in urls:
        with uproot.open(SRC / Path(url).name) as f:
            tree = f["Events"]
            gen += tree.num_entries
            branches = ["run", "luminosityBlock", *skim.TRIGGERS, *(f"Muon_{k}" for k in skim.MU)]
            for ev in tree.iterate(branches, step_size=skim.STEP, library="ak"):
                bits = [np.asarray(ev[t]) for t in skim.TRIGGERS]
                fired += [*(b.sum() for b in bits), np.logical_or.reduce(bits).sum()]
                parts.append(skim._chunk(ev, golden=ALL_LUMIS, triggers=skim.TRIGGERS))
    table = pa.concat_tables(parts)
    pq.write_table(table, OUT / f"{tag}.parquet")
    sel = selected(table=table)
    share = ", ".join(f"{t} {n / gen:.3f}" for t, n in zip([*skim.TRIGGERS, "either"], fired, strict=True))
    q = np.percentile(sel["mass"], [5, 25, 50, 75, 95]) if len(sel["mass"]) else []
    print(f"{tag}: {gen} generated; fired {share}; skim {table.num_rows}; selected opposite-sign {len(sel['mass'])} "
          f"({len(sel['mass']) / gen:.4f}); mass 5/25/50/75/95% {np.round(q, 2).tolist()} GeV", flush=True)  # fmt: skip


def main() -> None:
    """Skim both signal points and print their trigger shares and selection efficiencies."""
    OUT.mkdir(exist_ok=True)
    urls = [line.split()[0] for line in (SRC / "files.txt").read_text().splitlines()]
    for key, tag in POINTS.items():
        _point(tag=tag, urls=[u for u in urls if key in u])


if __name__ == "__main__":
    main()
