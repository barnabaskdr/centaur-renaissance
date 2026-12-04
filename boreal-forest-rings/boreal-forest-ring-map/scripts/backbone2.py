"""backbone.py's frozen ring test with a second input: each chip stacks the canopy and the bare-earth hillshade, where
rings sit on low domes (mound test, 2026-11-21). Model, training, candidates, split and rule are backbone.py's own.
Usage: backbone2.py dev SPLIT CANDS | test SPLIT CANDS  (from the probe folder; rule frozen in probe.md, 2026-11-21).
`dev` writes the cross-validated threshold to DEV before `test` reads it; `test` scores the held-out views once."""

import json
import random
import sys

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from scripts import terrain
from scripts.census import (
    BATCH,
    NEG_RATIO,
    PASS_PRECISION,
    PASS_RECALL,
    SEED,
    _chip as _chip1,
    _img,
    _curve,
    _halves,
    _prepare,
    _train_rows,
)

EPOCHS, LR, SIZE, FOLDS = 20, 1e-4, 96, 3  # 20 epochs from pretrained weights; chips upsampled 48 -> 96 px
DEV = "work/backbone2_dev.json"
SCORED = "work/backbone2_test_scored.json"
GPU = torch.device("mps")


def _net() -> torch.nn.Module:
    torch.manual_seed(SEED)
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Linear(512, 1)
    return net.to(GPU)


def _stack(dot: str) -> np.ndarray:
    shade = np.asarray(Image.open(terrain.OUT / f"{dot}.png").convert("L")).astype(np.float32) / 255
    return np.stack([_img(dot), shade])


def _chip(g: np.ndarray, x: float, y: float, r: float, angle: float = 0.0) -> np.ndarray:
    return np.stack([_chip1(c, x, y, r, angle) for c in g])


def _batch(chips: list[np.ndarray]) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(np.array(chips))).to(GPU)
    x = torch.nn.functional.interpolate(x, size=SIZE, mode="bilinear")
    return torch.cat([x, x[:, :1]], dim=1)  # canopy, hillshade, canopy into ImageNet's three channels


def _fit(pos: list[tuple], neg: list[tuple], imgs: dict[str, np.ndarray]) -> torch.nn.Module:
    """census.py's training loop and augmentation, on the pretrained net with Adam at LR for EPOCHS."""
    rng = np.random.default_rng(SEED)
    net = _net().train()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
    for _ in range(EPOCHS):
        pick = [neg[i] for i in rng.choice(len(neg), min(len(neg), NEG_RATIO * len(pos)), replace=False)]
        rows = [(q, 1.0) for q in pos] + [(q, 0.0) for q in pick]
        rng.shuffle(rows)
        for b in range(0, len(rows), BATCH):
            xs, ys = [], []
            for (dot, x, y, r), lab in rows[b : b + BATCH]:
                j = r * rng.uniform(-0.1, 0.1, 2)
                c = _chip(imgs[dot], x + j[0], y + j[1], r * rng.uniform(0.9, 1.1), rng.uniform(0, 2 * np.pi))
                xs.append(c[:, ::-1] if rng.random() < 0.5 else c)
                ys.append(lab)
            out = net(_batch(xs)).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, torch.tensor(ys, device=GPU))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def _predict(net: torch.nn.Module, dets: list[dict], imgs: dict[str, np.ndarray]) -> None:
    with torch.no_grad():
        for b in range(0, len(dets), 1024):
            part = dets[b : b + 1024]
            ps = np.zeros(len(part))
            for a in (0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
                xs = [_chip(imgs[d["dot"]], d["x"], d["y"], d["r"], a) for d in part]
                ps += torch.sigmoid(net(_batch(xs)).squeeze(1)).cpu().numpy() / 4
            for d, p in zip(part, ps):
                d["p"] = float(p)


def dev(split_path: str, cands_path: str) -> None:
    """Grouped FOLDS-fold CV over the training clusters; write the highest-recall threshold at precision >= 0.5."""
    dets, rings, views, _ = _prepare(split_path, cands_path)
    imgs = {dot: _stack(dot) for dot in {d["dot"] for d in dets}}
    tr = [d for d in dets if not d["test"]]
    tr_rings = [r for r in rings if r["test"] is False]
    cl = sorted({d["cluster"] for d in tr})
    random.Random(SEED).shuffle(cl)
    for k in range(FOLDS):
        hold = set(cl[k::FOLDS])
        net = _fit(*_train_rows(tr, tr_rings, views, {d["dot"] for d in tr if d["cluster"] not in hold}), imgs)
        _predict(net, [d for d in tr if d["cluster"] in hold], imgs)
        print(f"fold {k} done", flush=True)
    curve = _curve(tr, tr_rings)
    for q in curve[::2]:
        print(f"cv threshold {q[0]:.2f}: recall {q[1]:.2f}, precision {q[2]:.2f}, kept {q[3]}")
    best = max(curve, key=lambda q: (q[2] >= PASS_PRECISION, q[1]))
    json.dump({"threshold": best[0], "curve": curve}, open(DEV, "w"))
    print(f"chosen threshold {best[0]:.2f}")


def test(split_path: str, cands_path: str) -> None:
    """Fit on every training cluster and score the held-out clusters once at DEV's threshold."""
    t = json.load(open(DEV))["threshold"]
    dets, rings, views, _ = _prepare(split_path, cands_path)
    imgs = {dot: _stack(dot) for dot in {d["dot"] for d in dets}}
    tr = [d for d in dets if not d["test"]]
    net = _fit(*_train_rows(tr, [r for r in rings if r["test"] is False], views, {d["dot"] for d in tr}), imgs)
    te = [d for d in dets if d["test"]]
    _predict(net, te, imgs)
    te_rings = [r for r in rings if r["test"]]
    json.dump([{k: d[k] for k in ("dot", "x", "y", "r", "p")} for d in te], open(SCORED, "w"))
    for name, part, rs in _halves(te, te_rings, views):
        for q in _curve(part, rs):
            if q[0] == t:
                print(f"{name}: threshold {t:.2f}; held-out rings {len(rs)}, kept {q[3]}; "
                      f"recall {q[1]:.2f}, precision {q[2]:.2f}")  # fmt: skip
                if name == "all":
                    print(f"kill criterion passes (recall >= {PASS_RECALL} at precision >= {PASS_PRECISION}): "
                          f"{q[1] >= PASS_RECALL and q[2] >= PASS_PRECISION}")  # fmt: skip


if __name__ == "__main__":
    steps = {"dev": dev, "test": test}
    ok = len(sys.argv) == 4 and sys.argv[1] in steps
    steps[sys.argv[1]](sys.argv[2], sys.argv[3]) if ok else sys.exit("usage: backbone2.py dev|test SPLIT CANDS")
