"""Blind reproduction of 2502.14036's anti-isolated Upsilon rediscovery with our own CATHODE: conditional flows on the
5-9 and 10.6-16 GeV sidebands, sampled into 9-10.6 GeV under a quintic sideband mass fit, a BDT ensemble telling SR
data from the samples (5-fold), then a cut-and-count significance per sideband FPR working point. Frozen in probe.md
before the signal region is read; `cathode.py os|ss` runs one charge channel on data/skim_2016H/."""

import sys
from collections.abc import Callable

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

SEED = 20261120
SBL, SR, SBH = (5.0, 9.0), (9.0, 10.6), (10.6, 16.0)  # GeV, the paper's windows
MASK: tuple[float, float] | None = None  # GeV, a known resonance whose sideband bins every fit and flow leaves out
CUTS = {"mu0_pt": 17.0, "mu1_pt": 8.0, "mu0_pfRelIso04_all": 0.55, "mu1_pfRelIso04_all": 0.55}  # lower bounds
BIN_REL, DEGREE = 0.015, 5  # relative mass bin width and polynomial degree of every mass fit
FLOWS, LAYERS, HIDDEN, EPOCHS, OVERSAMPLE = 5, 8, 64, 100, 4
BDTS, FOLDS = 20, 5  # BDTs per fold; the paper averaged 100 in total
FPRS = (1.0, 0.5, 0.25, 0.1, 0.075, 0.05, 0.025, 0.01)
TARGET, TOL, SS_MAX = 5.7, 1.0, 3.0  # the paper's best cut-and-count Z; reproduction within 1 sigma; SS must stay below


def set_windows(
    sbl: tuple[float, float],
    *,
    sr: tuple[float, float],
    sbh: tuple[float, float],
    mask: tuple[float, float] | None = None,
) -> None:
    """Move the sidebands, signal region and sideband mask, for a scan that slides them over mass."""
    global SBL, SR, SBH, MASK
    SBL, SR, SBH, MASK = sbl, sr, sbh, mask


def _gap(m: np.ndarray) -> np.ndarray:
    e = _edges()
    hit = (e[1:] > MASK[0]) & (e[:-1] < MASK[1]) if MASK else np.zeros(len(e) - 1, dtype=bool)
    if not hit.any():  # whole bins below, so no fitted bin is part-emptied
        return np.zeros(len(m), dtype=bool)
    lo, hi = e[:-1][hit].min(), e[1:][hit].max()
    return (m > lo) & (m < hi) & ((m < SR[0]) | (m > SR[1]))


def _u(m: np.ndarray) -> np.ndarray:
    return (m - (SBL[0] + SBH[1]) / 2) / ((SBH[1] - SBL[0]) / 2)  # mass scaled to [-1, 1] over the sidebands


def _load(os_: bool) -> tuple[np.ndarray, np.ndarray]:
    t = pq.read_table("dl/data/skim_2016H").to_pydict()
    c = {k: np.asarray(v) for k, v in t.items()}
    keep = c["trigger"] & (c["os"] == os_) & (c["mass"] > SBL[0]) & (c["mass"] < SBH[1])
    for k, lo in CUTS.items():
        keep &= c[k] > lo
    ip = [np.log(np.clip(c[f"mu{i}_ip3d"], 1e-6, None)) for i in (0, 1)]  # cm
    x = np.stack([np.log(c["dimu_pt"]), *ip], axis=1)[keep]
    return c["mass"][keep], x


def _edges() -> np.ndarray:
    n = int(np.ceil(np.log(SBH[1] / SBL[0]) / np.log(1 + BIN_REL)))
    e = SBL[0] * (1 + BIN_REL) ** np.arange(n + 1)
    for b in (SR[0], SR[1]):
        e[np.argmin(abs(e - b))] = b  # land bin edges on the SR boundaries
    return e


def _fit(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e = _edges()
    n, _ = np.histogram(m, e)
    mid, w = (e[1:] + e[:-1]) / 2, np.diff(e)
    sb = ((mid < SR[0]) | (mid > SR[1])) & ~_gap(mid)
    u = _u(mid)
    v = np.vander(u, DEGREE + 1) * w[:, None]

    def nll(c: np.ndarray) -> float:
        mu = np.clip(v[sb] @ c, 1e-9, None)
        return float((mu - n[sb] * np.log(mu)).sum())

    c0 = np.linalg.lstsq(v[sb], n[sb], rcond=None)[0]
    res = minimize(nll, c0, method="BFGS")
    mu = np.clip(v[sb] @ res.x, 1e-9, None)
    fisher = (v[sb] * (n[sb] / mu**2)[:, None]).T @ v[sb]
    return e, res.x, np.linalg.pinv(fisher)


def _sr_bkg(m: np.ndarray) -> tuple[float, float]:
    e, c, cov = _fit(m)
    mid, w = (e[1:] + e[:-1]) / 2, np.diff(e)
    sr = (mid > SR[0]) & (mid < SR[1])
    g = (np.vander(_u(mid[sr]), DEGREE + 1) * w[sr, None]).sum(axis=0)
    return float(g @ c), float(np.sqrt(max(g @ cov @ g, 0.0)))


def _z(n: float, *, b: float, s: float) -> float:
    if n <= b:
        return 0.0
    s2 = max(s**2, 1e-9)
    t = n * np.log(n * (b + s2) / (b**2 + n * s2)) - b**2 / s2 * np.log(1 + s2 * (n - b) / (b * (b + s2)))
    return float(np.sqrt(max(2 * t, 0.0)))


class _Made(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        order, hid = np.arange(d), np.arange(HIDDEN) % (d - 1)
        self.m1 = torch.tensor(hid[:, None] >= order[None, :], dtype=torch.float32)
        self.mh = torch.tensor(hid[:, None] >= hid[None, :], dtype=torch.float32)
        m2 = torch.tensor(order[:, None] > hid[None, :], dtype=torch.float32)
        self.m2 = torch.cat([m2, m2])
        self.l1 = torch.nn.Linear(d, HIDDEN)
        self.c1 = torch.nn.Linear(1, HIDDEN)
        self.l2 = torch.nn.Linear(HIDDEN, HIDDEN)
        self.l3 = torch.nn.Linear(HIDDEN, 2 * d)
        self.c3 = torch.nn.Sequential(torch.nn.Linear(1, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 2 * d))

    def step(self, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(torch.nn.functional.linear(x, self.l1.weight * self.m1, self.l1.bias) + self.c1(m))
        h = torch.relu(torch.nn.functional.linear(h, self.l2.weight * self.mh, self.l2.bias))
        out = torch.nn.functional.linear(h, self.l3.weight * self.m2, self.l3.bias) + self.c3(
            m
        )  # the first feature sees m only here
        mu, a = out.chunk(2, dim=1)
        return mu, torch.tanh(a) * 3


class _Flow(torch.nn.Module):
    """Masked autoregressive flow of affine MADE layers conditioned on scaled mass, flipping features between layers."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = d
        self.made = [_Made(d) for _ in range(LAYERS)]
        self.layers = torch.nn.ModuleList(self.made)  # registers the parameters

    def log_prob(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        ld = torch.zeros(len(x))
        for layer in self.made:
            mu, a = layer.step(x, m)
            x = ((x - mu) * torch.exp(-a)).flip(1)
            ld = ld - a.sum(dim=1)
        return ld - 0.5 * (x**2).sum(dim=1) - 0.5 * self.d * np.log(2 * np.pi)

    def sample(self, m: torch.Tensor) -> torch.Tensor:
        z = torch.randn(len(m), self.d)
        for k in reversed(range(LAYERS)):
            z = z.flip(1)
            x = torch.zeros_like(z)
            for i in range(self.d):
                mu, a = self.made[k].step(x, m)
                x = x.clone()
                x[:, i] = z[:, i] * torch.exp(a[:, i]) + mu[:, i]
            z = x
        return z


def _flows(m: np.ndarray, *, x: np.ndarray) -> list[_Flow]:
    out = []
    for k in range(FLOWS):
        torch.manual_seed(SEED + k)
        rng = np.random.default_rng(SEED + k)
        idx = rng.permutation(len(m))
        val, tr = idx[: len(m) // 5], idx[len(m) // 5 :]
        f = _Flow(x.shape[1])
        opt = torch.optim.Adam(f.parameters(), lr=1e-3)
        xt, mt = torch.tensor(x, dtype=torch.float32), torch.tensor(_u(m[:, None]), dtype=torch.float32)
        best, state = np.inf, {q: w.clone() for q, w in f.state_dict().items()}
        for _ in range(EPOCHS):
            f.train()
            for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
                loss = -f.log_prob(xt[b], mt[b]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            f.eval()
            with torch.no_grad():
                v = float(-f.log_prob(xt[val], mt[val]).mean())
            if v < best:
                best, state = v, {q: w.clone() for q, w in f.state_dict().items()}
        f.load_state_dict(state)
        out.append(f.eval())
    return out


def _samples(flows: list[_Flow], *, m_sb: np.ndarray, n: int) -> np.ndarray:
    _e, c, _ = _fit(m_sb)
    rng = np.random.default_rng(SEED)
    grid = np.linspace(SR[0], SR[1], 2001)
    dens = np.clip(np.vander(_u(grid), DEGREE + 1) @ c, 0, None)
    cdf = np.cumsum(dens) / dens.sum()
    ms = np.interp(rng.random(n), cdf, grid)
    parts = np.array_split(ms, len(flows))
    with torch.no_grad():
        xs = [
            f.sample(torch.tensor(_u(p[:, None]), dtype=torch.float32)).numpy()
            for f, p in zip(flows, parts, strict=True)
        ]
    return np.concatenate(xs)


def _scores(x_sr: np.ndarray, *, x_bkg: np.ndarray, x_sb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.concatenate([x_sr, x_bkg])
    ys = np.r_[np.ones(len(x_sr)), np.zeros(len(x_bkg))]
    w = np.where(ys == 1, 1.0, len(x_sr) / len(x_bkg))
    sr_score, sb_score = np.zeros(len(x_sr)), np.zeros(len(x_sb))
    sb_fold = np.random.default_rng(SEED).integers(FOLDS, size=len(x_sb))
    for k, (tr, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(xs, ys)):
        for j in range(BDTS):
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=15, early_stopping=True,
                                                 validation_fraction=0.2, random_state=SEED + 100 * k + j)  # fmt: skip
            clf.fit(xs[tr], ys[tr], sample_weight=w[tr])
            sel = te[te < len(x_sr)]
            sr_score[sel] += clf.predict_proba(xs[sel])[:, 1] / BDTS
            sb_score[sb_fold == k] += clf.predict_proba(x_sb[sb_fold == k])[:, 1] / BDTS
    return sr_score, sb_score


def run(m: np.ndarray, x: np.ndarray) -> tuple[int, int, list[tuple[float, int, float, float, float]]]:
    """Sideband and SR counts, and (FPR, observed, background, its error, Z) per sideband FPR, at the set windows."""
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    sr = ~((m < SR[0]) | (m > SR[1]))
    sb = ~sr & ~_gap(m)
    flows = _flows(m[sb], x=x[sb])
    x_bkg = _samples(flows, m_sb=m[sb], n=OVERSAMPLE * int(sr.sum()))
    s_sr, s_sb = _scores(x[sr], x_bkg=x_bkg, x_sb=x[sb])
    rows = []
    for fpr in FPRS:
        cut = np.quantile(s_sb, 1 - fpr) if fpr < 1 else -np.inf
        keep_sb, keep_sr = s_sb >= cut, s_sr >= cut
        b, s = _sr_bkg(m[sb][keep_sb])
        rows.append((fpr, int(keep_sr.sum()), b, s, _z(float(keep_sr.sum()), b=b, s=s)))
    return int(sb.sum()), int(sr.sum()), rows


def main(load: Callable[[bool], tuple[np.ndarray, np.ndarray]] = _load) -> None:
    """Run one channel and print Z per sideband FPR, the best Z and the frozen verdict."""
    channel = sys.argv[1]
    n_sb, n_sr, rows = run(*load(channel == "os"))
    print(f"{channel}: {n_sb} sideband and {n_sr} signal-region events after cuts")
    for fpr, n, b, s, z in rows:
        print(f"FPR {fpr:.3f}: observed {n}, background {b:.1f} +- {s:.1f}, Z {z:.2f}")
    best = max(z for fpr, *_, z in rows if fpr < 1)
    if channel == "os":
        ok = best >= TARGET - TOL
        print(f"best Z {best:.2f} (p {norm.sf(best):.2e}); reproduction within {TOL} sigma of {TARGET}: {ok}")
    else:
        print(f"best Z {best:.2f}; same-sign stays below {SS_MAX}: {best < SS_MAX}")


if __name__ == "__main__":
    main() if len(sys.argv) == 2 and sys.argv[1] in ("os", "ss") else sys.exit("usage: cathode.py os|ss")
