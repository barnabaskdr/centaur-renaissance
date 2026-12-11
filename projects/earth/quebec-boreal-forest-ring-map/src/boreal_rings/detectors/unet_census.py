"""Test the U-net ring detector frozen in probe.md: a centre heatmap and radius map over whole 5 m lidar views.

Peaks are scored by annulus_cnn_census.py's suppression, match rule and pass line on data/split-r2.yaml's held-out
rings. Args: time SPLIT | dev SPLIT DEV K (fit fold K) | curve SPLIT DEV (pool folds) | test SPLIT DEV SCORED."""

import json
import os
import random
import sys
import time

import numpy as np
import torch
import yaml
from torch import nn

from boreal_rings.detectors import annulus_cnn_census as census

SEED, FOLDS = 20261117, 3
SIDE, CROP = 500, 384  # views downsampled 2x to 5 m pixels; training crops, so batches see varied windows
EPOCHS, BATCH, LR = 70, 8, 1e-3  # 22 s an epoch on MPS over 308 views, so a full fit stays under 30 minutes
WIDTHS = (16, 32, 64, 128, 256)  # four poolings: the deepest cell spans 80 m and the field covers an 810 m ring
PEAKS, MIN_P = 600, 0.01
PX = census.PX_M * census.N / SIDE  # metres per U-net pixel
R_MAX = 810 / 2 / PX  # radius head clamp, U-net pixels: off-centre it is untrained and ran to 1e10


def _device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _block(a: int, *, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())  # fmt: skip


class UNet(nn.Module):
    """Encoder-decoder with skip links; channel 0 is the centre logit, channel 1 the log radius in U-net pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.down = nn.ModuleList([_block(a, b=b) for a, b in zip((1, *WIDTHS[:-1]), WIDTHS, strict=False)])
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(WIDTHS[:-1], WIDTHS[1:], strict=False)]
        )
        self.dec = nn.ModuleList([_block(2 * a, b=a) for a in WIDTHS[:-1]])
        self.head = nn.Conv2d(WIDTHS[0], 2, 1)

    def heads(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.dec[i](torch.cat([skips[i], self.up[i](x)], dim=1))
        return self.head(x)


def _view(dot: str) -> np.ndarray:
    g = census._img(dot)
    g = g.reshape(SIDE, 2, SIDE, 2).mean(axis=(1, 3))
    return ((g - g.mean()) / (g.std() + 1e-3)).astype(np.float32)


# Per view: Gaussian centre heatmap, log-radius map, and a mask zeroing the loss around rings not to train on.
def _targets(
    views: dict, *, dots: list[str], rings: list[dict]
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    out = {}
    for dot in dots:
        heat, logr = np.zeros((SIDE, SIDE), np.float32), np.zeros((SIDE, SIDE), np.float32)
        mask = np.ones((SIDE, SIDE), np.float32)
        for r in rings:
            if (px := census._pixel(views[dot], lat=r["lat"], lon=r["lon"])) is None:
                continue
            x, y, rad = px[0] / 2, px[1] / 2, r["diameter_m"] / 2 / PX
            d2 = (xx - x) ** 2 + (yy - y) ** 2
            if r["test"] is not False:  # a held-out or unhosted ring seen from a training view is neither ring nor none
                mask[d2 <= (1.5 * rad) ** 2] = 0
                continue
            g = np.exp(-d2 / (2 * max(2.0, 0.15 * rad) ** 2)).astype(np.float32)
            g[min(int(round(y)), SIDE - 1), min(int(round(x)), SIDE - 1)] = 1.0  # the focal loss's positive pixel
            logr[g > heat] = np.log(rad)
            heat = np.maximum(heat, g)
        out[dot] = (heat, logr, mask)
    return out


# CenterNet's penalty-reduced focal loss on the heatmap, plus L1 on log radius near centres.
def _loss(out: torch.Tensor, *, heat: torch.Tensor, logr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(out[:, 0]).clamp(1e-4, 1 - 1e-4)
    peak = heat >= 0.999
    pos = -((1 - p) ** 2) * torch.log(p) * peak
    neg = -((1 - heat) ** 4) * p**2 * torch.log(1 - p) * ~peak
    n = peak.sum().clamp(min=1)
    focal = ((pos + neg) * mask).sum() / n
    near = (heat > 0.5) & (mask > 0)
    reg = (out[:, 1] - logr).abs()[near].mean() if near.any() else out.sum() * 0
    return focal + reg


def _fit(dots: list[str], imgs: dict, tgt: dict, epochs: int = EPOCHS) -> UNet:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    dev = _device()
    net = UNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    net.train()
    for _ in range(epochs):
        order = list(rng.permutation(dots))
        for b in range(0, len(order), BATCH):
            stack = []
            for dot in order[b : b + BATCH]:
                y0, x0 = rng.integers(0, SIDE - CROP + 1, 2)
                arrs = [a[y0 : y0 + CROP, x0 : x0 + CROP] for a in (imgs[dot], *tgt[dot])]
                k = int(rng.integers(0, 4))
                flip = rng.random() < 0.5
                arrs = [np.rot90(a, k)[:, ::-1] if flip else np.rot90(a, k) for a in arrs]
                stack.append(np.stack(arrs))
            t = torch.from_numpy(np.ascontiguousarray(np.array(stack))).to(dev)
            loss = _loss(net.heads(t[:, :1]), heat=t[:, 1], logr=t[:, 2], mask=t[:, 3])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return net.eval()


# Heatmap peaks averaged over four rotations, as annulus_cnn_census.py detections at 2.5 m pixels for its scoring.
def _detect(net: UNet, *, dots: list[str], imgs: dict, views: dict, split: dict) -> list[dict]:
    dev = _device()
    out = []
    with torch.no_grad():
        for dot in dots:
            pad = np.zeros((512, 512), np.float32)
            pad[:SIDE, :SIDE] = imgs[dot]
            heat, logr = np.zeros((512, 512), np.float32), np.zeros((512, 512), np.float32)
            for k in range(4):
                x = torch.from_numpy(np.ascontiguousarray(np.rot90(pad, k))[None, None]).to(dev)
                o = net.heads(x)[0].cpu().numpy()
                heat += np.rot90(1 / (1 + np.exp(-o[0])), -k) / 4
                logr += np.rot90(o[1], -k) / 4
            heat, logr = heat[:SIDE, :SIDE], logr[:SIDE, :SIDE]
            hp = torch.from_numpy(np.ascontiguousarray(heat))[None, None]
            peaks = (hp == nn.functional.max_pool2d(hp, 3, stride=1, padding=1))[0, 0].numpy() & (heat > MIN_P)
            ys, xs = np.nonzero(peaks)
            for i in np.argsort(-heat[ys, xs])[:PEAKS]:
                y, x = int(ys[i]), int(xs[i])
                d = {
                    "dot": dot,
                    "x": 2 * x + 1,
                    "y": 2 * y + 1,
                    "r": float(np.exp(np.clip(logr[y, x], 0, np.log(R_MAX))) * 2),
                    "p": float(heat[y, x]),
                }
                d["m"] = census._xy(*census._lonlat(views[dot], x=d["x"], y=d["y"]))
                out.append(d | split[dot])
    return out


def _prepare(split_path: str) -> tuple[dict, dict, list[dict], dict]:
    views, sp = census._views(), yaml.safe_load(open(split_path))["views"]
    rings = json.load(open("data/ring-labels.json"))
    for r in rings:
        r["m"] = census._xy(r["lat"], r["lon"])
        hosts = [d for d in sp if census._pixel(views[d], lat=r["lat"], lon=r["lon"])]
        r["test"] = any(sp[d]["test"] for d in hosts) if hosts else None
    imgs = {d: _view(d) for d in sp}
    return views, sp, rings, imgs


def timing(split_path: str) -> None:
    """Time one epoch on the training views, to size the run; no held-out view is read."""
    views, sp, rings, imgs = _prepare(split_path)
    tr = sorted(d for d in sp if not sp[d]["test"])
    tgt = _targets(views, dots=tr, rings=rings)
    t = time.time()
    _fit(tr, imgs, tgt, epochs=1)
    print(f"{len(tr)} training views; one epoch {time.time() - t:.0f} s on {_device()}")


def dev(split_path: str, dev_json: str, k: int) -> None:
    """One fold of grouped cross-validation over training clusters; with every fold written, the curve and threshold."""
    views, sp, rings, imgs = _prepare(split_path)
    tr = sorted(d for d in sp if not sp[d]["test"])
    cl = sorted({sp[d]["cluster"] for d in tr})
    random.Random(SEED).shuffle(cl)
    hold = set(cl[k::FOLDS])
    net = _fit([d for d in tr if sp[d]["cluster"] not in hold], imgs, _targets(views, dots=tr, rings=rings))
    dets = _detect(net, dots=[d for d in tr if sp[d]["cluster"] in hold], imgs=imgs, views=views, split=sp)
    json.dump([{q: d[q] for q in ("dot", "x", "y", "r", "p")} for d in dets], open(f"{dev_json}.fold{k}", "w"))
    print(f"fold {k + 1} of {FOLDS} done", flush=True)
    if all(os.path.exists(f"{dev_json}.fold{f}") for f in range(FOLDS)):
        curve(split_path, dev_json)


def curve(split_path: str, dev_json: str) -> None:
    """Pool the written folds into the out-of-fold curve and the threshold the test uses."""
    views, _, rings, _ = _prepare(split_path)
    dets = [d for f in range(FOLDS) for d in json.load(open(f"{dev_json}.fold{f}"))]
    for d in dets:
        d["r"] = float(np.clip(d["r"], 2, 2 * R_MAX))  # folds written before the clamp
        d["m"] = census._xy(*census._lonlat(views[d["dot"]], x=d["x"], y=d["y"]))
    cv = census._curve(dets, rings=[r for r in rings if r["test"] is False])
    for q in cv:
        print(f"cv threshold {q[0]:.2f}: recall {q[1]:.2f}, precision {q[2]:.2f}, kept {q[3]}")
    best = max(cv, key=lambda q: (q[2] >= census.PASS_PRECISION, q[1]))
    print(f"chosen threshold {best[0]:.2f}")
    json.dump({"threshold": best[0], "curve": cv}, open(dev_json, "w"))


def test(split_path: str, dev_json: str, scored_json: str) -> None:
    """Fit on every training view, score the held-out views once at dev's threshold, and apply the pass line."""
    t = json.load(open(dev_json))["threshold"]
    views, sp, rings, imgs = _prepare(split_path)
    tr = sorted(d for d in sp if not sp[d]["test"])
    net = _fit(tr, imgs, _targets(views, dots=tr, rings=rings))
    te = _detect(net, dots=sorted(d for d in sp if sp[d]["test"]), imgs=imgs, views=views, split=sp)
    json.dump([{k: d[k] for k in ("dot", "x", "y", "r", "p")} for d in te], open(scored_json, "w"))
    te_rings = [r for r in rings if r["test"]]
    for name, part, rs in census._halves(te, te_rings=te_rings, views=views):
        for q in census._curve(part, rings=rs):
            if q[0] == t:
                print(f"{name}: threshold {t:.2f}; held-out rings {len(rs)}, kept {q[3]}; "
                      f"recall {q[1]:.2f}, precision {q[2]:.2f}")  # fmt: skip
                if name == "all":
                    ok = q[1] >= census.PASS_RECALL and q[2] >= census.PASS_PRECISION
                    print(f"kill criterion passes (recall >= {census.PASS_RECALL} at precision >= "
                          f"{census.PASS_PRECISION}): {ok}")  # fmt: skip


if __name__ == "__main__":
    stage, a = sys.argv[1], sys.argv[2:]
    torch.set_num_threads(4)
    {
        "time": lambda: timing(a[0]),
        "dev": lambda: dev(a[0], a[1], int(a[2])),
        "curve": lambda: curve(a[0], a[1]),
        "test": lambda: test(a[0], a[1], a[2]),
    }[stage]()
