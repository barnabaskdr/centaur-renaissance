"""Post-hoc checks the 2026-11-29 cold read of note.md asked for, none preregistered. sim and persist: false passes on
memory-free synthetic indices (persist with persistent benchmark noise) and power with an injected effect; real: block
bootstrap, other caps, prewhitened size, density control and injection; precip: oak on temperature given rain.
Arguments: sim|persist|real|precip DL_DIR"""

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weather_memory.core import difference_test as memory_diff
from weather_memory.core import memory_window_test as memory
from weather_memory.core.lowland_difference_test import index
from weather_memory.core.lowland_oak_sizes import czech, site, size
from weather_memory.core.memory_window_test import NOTABLE, SEED
from weather_memory.replications import low_countries as memory_lowcountries

PERMS, BOOT, SIMS, BLOCK_YEARS = 2000, 2000, 400, 10
SIM_PERMS = 500
INJECT = (0.15, 0.28, 0.40)  # index units per log year; 0.28 is the Alpine Swiss and Czech size
R2S = (0.02, 0.08, 0.25, 0.50)


def _rows(dl: Path) -> dict[str, pd.DataFrame]:
    d = memory_diff.load(dl=dl, col=5)
    out = {f"{c} Alpine": d[d["country"] == c][["year", "month", "index", "z"]] for c in ("CH", "CZ", "DE")}
    out["LC Alpine"] = memory_lowcountries.load(dl=dl)[["year", "month", "index", "z"]]
    for region in ("CZ", "DE", "CH"):
        out[f"{region} Czech oak"] = index(dl=dl, region=region).merge(size(dl=dl, code="Cze"), on="year")
    return {k: v.sort_values("year").reset_index(drop=True) for k, v in out.items()}


class Design:
    """The frozen difference test's design on one region: tested summers, gaps and the linear slope weights."""

    def __init__(self, g: pd.DataFrame, *, cap: int, density: bool) -> None:
        setattr(memory, "CAP", cap)  # noqa: B010 the frozen module reads its own constant, which ty types as a literal
        self.g, self.cap = g, cap
        lo_y, hi_y = int(g["year"].min()) + cap, int(g["year"].max()) - cap
        self.tested = ((g["year"] >= lo_y) & (g["year"] <= hi_y) & (g["z"].abs() >= NOTABLE)).to_numpy()
        self.t = g[self.tested].reset_index(drop=True)
        zs = g[["year", "month", "z"]]
        self.gm, self.gp = memory.gaps(self.t, z_all=zs, future=False), memory.gaps(self.t, z_all=zs, future=True)
        years = set(g["year"])
        dens = np.array([sum(y - k in years for k in range(1, cap + 1)) / cap for y in self.t["year"]])
        base = [self.t["z"].abs().to_numpy(), (self.t["year"] - self.t["year"].mean()).to_numpy()]
        self.extra = [dens] if density else []
        self.sign = np.sign(self.t["z"].to_numpy())
        self.base = base

    def _w(self, pick: np.ndarray) -> np.ndarray:
        cols = [c[pick] for c in self.base + self.extra]
        xm = np.column_stack([np.ones(len(pick)), np.log(self.gm[pick]), *cols])
        xp = np.column_stack([np.ones(len(pick)), np.log(self.gp[pick]), *cols])
        return np.linalg.pinv(xm)[1] - np.linalg.pinv(xp)[1]

    def run(self, idx: np.ndarray, *, rng: np.random.Generator, perms: int, boot: bool) -> dict[str, float]:
        """Memory minus placebo for index values idx, its block-permutation p and, if asked, both intervals."""
        z = self.g["z"].to_numpy()
        res = idx - np.polyval(np.polyfit(z, idx, 3), z)
        every = np.arange(len(self.t))
        w = self._w(every)
        obs = float(w @ (self.sign * res[self.tested]))
        blocks = [np.arange(i, min(i + 10, len(res))) for i in range(0, len(res), 10)]
        null = np.array([w @ (self.sign * res[np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])][
            self.tested]) for _ in range(perms)])  # fmt: skip
        out = {"n": len(self.t), "obs": obs, "p": float((null >= obs).mean())}
        if boot:
            sr = self.sign * res[self.tested]
            one = [self._w(p) @ sr[p] for p in (rng.integers(0, len(sr), len(sr)) for _ in range(BOOT))]
            yrs = self.t["year"].to_numpy()
            bid = (yrs - yrs.min()) // BLOCK_YEARS
            ids = np.unique(bid)
            blk = []
            for _ in range(BOOT):
                pick = np.concatenate([np.flatnonzero(bid == b) for b in rng.choice(ids, len(ids))])
                blk.append(self._w(pick) @ sr[pick])
            out |= dict(zip(("lo", "hi"), np.percentile(one, [2.5, 97.5]), strict=True))
            out |= dict(zip(("blo", "bhi"), np.percentile(blk, [2.5, 97.5]), strict=True))
        return out


def _prewhiten(g: pd.DataFrame) -> pd.DataFrame:
    z = g["z"].to_numpy()
    phi = np.corrcoef(z[:-1], z[1:])[0, 1]
    e = np.r_[z[0], z[1:] - phi * z[:-1]]
    return g.assign(z=(e - e.mean()) / e.std())


def _inject(d: Design, *, delta: float) -> np.ndarray:
    idx = d.g["index"].to_numpy().copy()
    idx[d.tested] += d.sign * delta * (np.log(d.gm) - np.log(d.gm).mean())
    return idx


def real(dl: Path) -> None:
    """Print each primary row under the frozen design with both intervals, then the variants."""
    rows = _rows(dl)
    for name, g in rows.items():
        rng = np.random.default_rng(SEED)
        d = Design(g, cap=20, density=False)
        r = d.run(g["index"].to_numpy(), rng=rng, perms=PERMS, boot=True)
        print(f"{name}: n {r['n']}, diff {r['obs']:+.3f}, p {r['p']:.3f}, summer CI {r['lo']:+.3f} to "
              f"{r['hi']:+.3f}, {BLOCK_YEARS}-year block CI {r['blo']:+.3f} to {r['bhi']:+.3f}")  # fmt: skip
        for cap in (10, 15, 30):
            v = Design(g, cap=cap, density=False).run(
                g["index"].to_numpy(), rng=np.random.default_rng(SEED), perms=PERMS, boot=False
            )
            print(f"  cap {cap}: n {v['n']}, diff {v['obs']:+.3f}, p {v['p']:.3f}")
        pw = _prewhiten(g)
        v = Design(pw, cap=20, density=False).run(
            pw["index"].to_numpy(), rng=np.random.default_rng(SEED), perms=PERMS, boot=False
        )
        print(f"  prewhitened size: n {v['n']}, diff {v['obs']:+.3f}, p {v['p']:.3f}")
        v = Design(g, cap=20, density=True).run(
            g["index"].to_numpy(), rng=np.random.default_rng(SEED), perms=PERMS, boot=False
        )
        print(f"  source-density control: n {v['n']}, diff {v['obs']:+.3f}, p {v['p']:.3f}")
        if "oak" in name:
            for delta in INJECT:
                v = d.run(_inject(d, delta=delta), rng=np.random.default_rng(SEED), perms=PERMS, boot=False)
                print(f"  injected {delta:.2f}: diff {v['obs']:+.3f}, p {v['p']:.3f}")


def sim(dl: Path) -> None:
    """Print false-pass rates on memory-free synthetic indices by benchmark R², and power with injected effects."""
    rows = _rows(dl)
    rng = np.random.default_rng(SEED)
    for name in ("CZ Alpine", "CH Alpine", "CZ Czech oak"):
        g = rows[name]
        d = Design(g, cap=20, density=False)
        z, idx = g["z"].to_numpy(), g["index"].to_numpy()
        res = idx - np.polyval(np.polyfit(z, idx, 3), z)
        phi = float(np.corrcoef(res[:-1], res[1:])[0, 1])
        print(f"{name}: real R2 {1 - res.var() / idx.var():.3f}, residual lag-1 r {phi:+.3f}")
        for r2 in R2S:
            for delta in (0.0, *INJECT):
                passed = 0
                for _ in range(SIMS):
                    e = np.empty(len(z))
                    e[0] = rng.standard_normal()
                    for i in range(1, len(z)):
                        e[i] = phi * e[i - 1] + np.sqrt(1 - phi**2) * rng.standard_normal()
                    syn = (np.sqrt(r2) * z + np.sqrt(1 - r2) * e) * idx.std()
                    syn = np.round(syn * 3) / 3
                    if delta:
                        syn[d.tested] += d.sign * delta * (np.log(d.gm) - np.log(d.gm).mean())
                    passed += d.run(syn, rng=rng, perms=SIM_PERMS, boot=False)["p"] < 0.05
                share = passed / SIMS
                tag = "false-pass rate" if not delta else f"power at {delta:.2f}"
                print(f"  R2 {r2:.2f}, {tag}: {share:.3f} (SE {np.sqrt(share * (1 - share) / SIMS):.3f})")


def _ar1(rng: np.random.Generator, *, n: int, phi: float) -> np.ndarray:
    e = np.empty(n)
    e[0] = rng.standard_normal()
    for i in range(1, n):
        e[i] = phi * e[i - 1] + np.sqrt(1 - phi**2) * rng.standard_normal()
    return e


def persist(dl: Path) -> None:
    """Print false-pass rates when the index tracks a true summer and the benchmark adds persistent noise to it."""
    rows = _rows(dl)
    rng = np.random.default_rng(SEED)
    g = rows["CZ Alpine"]
    for name in ("CZ Alpine", "CZ Czech oak"):
        z = rows[name]["z"].to_numpy()
        print(f"{name}: size lag-1 r {np.corrcoef(z[:-1], z[1:])[0, 1]:+.3f}")
    sd = g["index"].std()
    for r2 in (0.08, 0.25):
        for phi in (0.0, 0.3, 0.6):
            passed = 0
            for _ in range(SIMS):
                truth = _ar1(rng, n=len(g), phi=0.1)
                bench = np.sqrt(r2) * truth + np.sqrt(1 - r2) * _ar1(rng, n=len(g), phi=phi)
                syn = g.assign(z=(bench - bench.mean()) / bench.std())
                idx = np.round(truth * sd * 3) / 3
                passed += Design(syn, cap=20, density=False).run(idx, rng=rng, perms=SIM_PERMS, boot=False)["p"] < 0.05
            share = passed / SIMS
            print(f"  R2 {r2:.2f}, benchmark noise lag-1 {phi:.1f}: false-pass rate {share:.3f} "
                  f"(SE {np.sqrt(share * (1 - share) / SIMS):.3f})")  # fmt: skip


def precip(dl: Path) -> None:
    """Print each oak's correlation with instrumental JJA temperature, raw and partial on Klementinum JJA rain."""
    rain: dict[int, float] = {}
    with gzip.open(dl / "klem.csv.gz", "rt") as fh:
        for line in fh:
            f = line.split(",")
            if f[2] == "PRCP" and f[1][4:6] in ("06", "07", "08"):
                rain[int(f[1][:4])] = rain.get(int(f[1][:4]), 0.0) + float(f[3]) / 10
    jja = [pd.read_csv(dl / f"dobrovolny2010temperature-{m}-noaa.txt", sep="\t", comment="#") for m in
           ("jun", "jul", "aug")]  # fmt: skip
    temp = pd.concat([d.set_index("age_CE")["INSTR"] for d in jja], axis=1).dropna().mean(axis=1)
    for code in ("Cze", "Lai", "Fon"):
        raw = (czech(dl) if code == "Cze" else site(dl, code=code)).set_index("year")["d18o"]
        years = sorted(set(raw.index) & set(temp.index) & {y for y in rain if 1804 <= y <= 2004})
        o, t_, r_ = raw[years].to_numpy(), temp[years].to_numpy(), np.array([rain[y] for y in years])
        rot = np.corrcoef(o, t_)[0, 1]
        ror, rtr = np.corrcoef(o, r_)[0, 1], np.corrcoef(t_, r_)[0, 1]
        part = (rot - ror * rtr) / np.sqrt((1 - ror**2) * (1 - rtr**2))
        print(f"{code}: {years[0]}-{years[-1]}, n {len(years)}; r with JJA temperature {rot:+.3f}, with JJA rain "
              f"{ror:+.3f}; temperature and rain {rtr:+.3f}; partial r on temperature given rain "
              f"{part:+.3f}")  # fmt: skip


if __name__ == "__main__":
    {"sim": sim, "persist": persist, "real": real, "precip": precip}[sys.argv[1]](Path(sys.argv[2]))
