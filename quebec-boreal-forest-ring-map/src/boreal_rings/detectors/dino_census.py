"""Rerun resnet_census.py's frozen ring test with DINOv3 SAT-493M fine-tuned on Esri colour at zoom 17 (0.78 m).

Candidates, split, matching and rule are annulus_cnn_census.py's. Usage: dino_census.py fetch|time|fold K|pick|test
SPLIT [CANDS]: fold scores one CV fold, pick sets the threshold, test scores the held-out views once."""

import csv
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import KDTree
from transformers import AutoModel

from boreal_rings.detectors.annulus_cnn_census import (
    BATCH,
    NEG_RATIO,
    PASS_PRECISION,
    PASS_RECALL,
    SEED,
    N,
    _curve,
    _halves,
    _lonlat,
    _match,
    _pixel,
    _train_rows,
    _views,
    _xy,
)
from boreal_rings.sources import esri_imagery_views as sat_views

MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"
MEAN, STD = (0.430, 0.411, 0.296), (0.213, 0.156, 0.143)  # the SAT-493M normalisation from the DINOv3 model card
ZOOM, SIDE = 17, 3200  # Esri zoom 17 is 0.78 m here, the nearest to SAT-493M's 0.6 m; SIDE px per 2.5 km view
SIZE, TRAIN_BLOCKS = 112, 4  # 3 radii at 112 px (224 is 3.9x slower); the last 4 of 24 blocks learn
EPOCHS, LR, HEAD_LR, FOLDS = 5, 2e-5, 1e-3, 3  # 5 epochs keep a fold under 30 min (21 ms a training chip)
SAT = "data/sat17"
WORK = "work/"
DEV, SCORED = WORK + "dino_ft_dev.json", WORK + "dino_ft_test_scored.json"
GPU = torch.device("mps")


def fetch(split_path: str) -> None:
    """Stitch each split view's zoom-ZOOM Esri square at SIDE px, four views at a time, skipping ones on disk."""
    Path(SAT).mkdir(exist_ok=True)
    views = _views()
    todo = [d for d in yaml.safe_load(open(split_path))["views"] if not Path(f"{SAT}/{d}.jpg").exists()]

    def one(d: str) -> None:
        img = sat_views.view(sat_views.URL, views[d]["lat"], views[d]["lon"], z=ZOOM, n=SIDE)
        img.save(f"{SAT}/{d}.jpg", quality=92)
        print(d, flush=True)

    with ThreadPoolExecutor(max_workers=sat_views.VIEWS_AT_ONCE) as pool:
        list(pool.map(one, todo))


# annulus_cnn_census.py's _prepare without loading the lidar views, which this test never reads.
def _prepare(split_path: str, *, cands_path: str) -> tuple[list[dict], list[dict], dict]:
    views, sp = _views(), yaml.safe_load(open(split_path))["views"]
    rings = [r for r in json.load(open("data/ring-labels.json")) if r["dot"] in views]
    for r in rings:
        r["m"] = _xy(r["lat"], r["lon"])
        hosts = [d for d in sp if _pixel(views[d], lat=r["lat"], lon=r["lon"])]
        r["test"] = any(sp[d]["test"] for d in hosts) if hosts else None
    rtree = KDTree(np.array([r["m"] for r in rings]))
    dets = [c | sp[c["dot"]] for c in json.load(open(cands_path)) if c["dot"] in sp]
    for c in dets:
        c["m"] = _xy(*_lonlat(views[c["dot"]], x=c["x"], y=c["y"]))
        c["pos"] = any(_match(c, ring=rings[j]) for j in rtree.query_ball_point(c["m"], 210.0))
    return dets, rings, views


def _rgb(dot: str) -> np.ndarray:
    return np.asarray(Image.open(f"{SAT}/{dot}.jpg").convert("RGB")).transpose(2, 0, 1)


# annulus_cnn_census.py's chip (3 radii across, rotated) on the colour view, its 1000 px frame scaled to SIDE.
def _chip(rgb: np.ndarray, x: float, y: float, r: float, angle: float) -> np.ndarray:
    s = SIDE / N
    t = np.linspace(-1.5, 1.5, SIZE) * r * s
    u, w = np.meshgrid(t, t)
    c, si = np.cos(angle), np.sin(angle)
    coords = [y * s + si * u + c * w, x * s + c * u - si * w]
    return np.stack([map_coordinates(ch, coords, order=1, mode="reflect") for ch in rgb]).astype(np.uint8)


# Chips for (dot, x, y, r) rows, each view decoded once; with rng, resnet_census.py's jitter, scale, turn and flip.
def _chips(rows: list[tuple], *, rng: np.random.Generator | None) -> np.ndarray:
    out = np.zeros((len(rows), 3, SIZE, SIZE), np.uint8)
    by_dot: dict[str, list[int]] = {}
    for i, q in enumerate(rows):
        by_dot.setdefault(q[0], []).append(i)
    for dot, idx in by_dot.items():
        rgb = _rgb(dot)
        for i in idx:
            _, x, y, r = rows[i]
            if rng is None:
                out[i] = _chip(rgb, x, y, r, 0.0)
                continue
            j = r * rng.uniform(-0.1, 0.1, 2)
            c = _chip(rgb, x + j[0], y + j[1], r * rng.uniform(0.9, 1.1), rng.uniform(0, 2 * np.pi))
            out[i] = c[:, :, ::-1] if rng.random() < 0.5 else c
    return out


class _Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(SEED)
        self.vit = AutoModel.from_pretrained(MODEL)
        for p in self.vit.parameters():
            p.requires_grad = False
        for p in [*self.vit.model.layer[-TRAIN_BLOCKS:].parameters(), *self.vit.norm.parameters()]:
            p.requires_grad = True
        self.head = torch.nn.Linear(self.vit.config.hidden_size, 1)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        mean, std = (torch.tensor(v, device=x.device)[None, :, None, None] * 255 for v in (MEAN, STD))
        h = self.vit(pixel_values=(x.float() - mean) / std).last_hidden_state[:, 0]
        return self.head(h).squeeze(1)


# resnet_census.py's loop: each epoch all positives and NEG_RATIO times as many fresh negatives, AdamW.
def _fit(pos: list[tuple], neg: list[tuple], epochs: int = EPOCHS) -> _Net:
    rng = np.random.default_rng(SEED)
    net = _Net().to(GPU).train()
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in net.vit.parameters() if p.requires_grad], "lr": LR},
            {"params": net.head.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=1e-4,
    )
    for e in range(epochs):
        pick = [neg[i] for i in rng.choice(len(neg), min(len(neg), NEG_RATIO * len(pos)), replace=False)]
        rows = pos + pick
        ys = np.r_[np.ones(len(pos)), np.zeros(len(pick))].astype(np.float32)
        xs = _chips(rows, rng=rng)
        order = rng.permutation(len(rows))
        t0 = time.time()
        for b in range(0, len(order), BATCH // 4):
            i = order[b : b + BATCH // 4]
            x = torch.from_numpy(xs[i]).to(GPU)
            with torch.autocast("mps", dtype=torch.bfloat16):
                out = net.score(x)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), torch.from_numpy(ys[i]).to(GPU))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {e}: {len(rows)} chips, {time.time() - t0:.0f} s", flush=True)
    return net.eval()


def _view_chips(part: list[dict]) -> np.ndarray:
    return _chips([(d["dot"], d["x"], d["y"], d["r"]) for d in part], rng=None)


# Each candidate's probability, unturned, view by view, the next 4 views cut on CPU threads meanwhile.
def _predict(net: _Net, *, dets: list[dict]) -> None:
    by_dot: dict[str, list[dict]] = {}
    for d in dets:
        by_dot.setdefault(d["dot"], []).append(d)
    parts = list(by_dot.values())
    with ThreadPoolExecutor(max_workers=3) as pool, torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        cut = [pool.submit(_view_chips, part) for part in parts[:4]]
        for i, part in enumerate(parts):
            xs = cut[i].result()
            if i + 4 < len(parts):
                cut.append(pool.submit(_view_chips, parts[i + 4]))
            ps = np.zeros(len(part))
            for b in range(0, len(xs), 256):
                ps[b : b + 256] = (
                    torch.sigmoid(net.score(torch.from_numpy(xs[b : b + 256]).to(GPU)).float()).cpu().numpy()
                )
            for d, p in zip(part, ps, strict=False):
                d["p"] = float(p)


def _folds(tr: list[dict]) -> list[set[int]]:
    cl = sorted({d["cluster"] for d in tr})
    random.Random(SEED).shuffle(cl)
    return [set(cl[k::FOLDS]) for k in range(FOLDS)]


def time_unit(split_path: str, cands_path: str) -> None:
    """One epoch's chips on a tenth of fold 0's training rows, and six views' prediction, to project the run."""
    dets, rings, views = _prepare(split_path, cands_path=cands_path)
    tr = [d for d in dets if not d["test"]]
    hold = _folds(tr)[0]
    pos, neg = _train_rows(
        tr,
        rings=[r for r in rings if r["test"] is False],
        views=views,
        dots={d["dot"] for d in tr if d["cluster"] not in hold},
    )
    print(f"fold 0: {len(pos)} positives, {len(neg)} negatives; an epoch is {len(pos) * (1 + NEG_RATIO)} chips")
    t = time.time()
    net = _fit(pos[: len(pos) // 10], neg, epochs=1)
    print(f"train: {(time.time() - t) / (len(pos) // 10 * (1 + NEG_RATIO)) * 1000:.1f} ms a chip, model load included")
    six = set(sorted({d["dot"] for d in tr})[:6])
    one = [d for d in tr if d["dot"] in six]
    t = time.time()
    _predict(net, dets=one)
    print(f"predict: {(time.time() - t) / len(one) * 1000:.1f} ms a candidate; {len(dets)} candidates in all")


def fold(k: str, split_path: str, cands_path: str) -> None:
    """Fit on the training clusters outside fold K and write its held-back clusters' scores."""
    dets, rings, views = _prepare(split_path, cands_path=cands_path)
    tr = [d for d in dets if not d["test"]]
    hold = _folds(tr)[int(k)]
    net = _fit(
        *_train_rows(
            tr,
            rings=[r for r in rings if r["test"] is False],
            views=views,
            dots={d["dot"] for d in tr if d["cluster"] not in hold},
        )
    )
    part = [d for d in tr if d["cluster"] in hold]
    _predict(net, dets=part)
    json.dump([{f: d[f] for f in ("dot", "x", "y", "p")} for d in part], open(WORK + f"dino_ft_fold{k}.json", "w"))


def pick(split_path: str, cands_path: str) -> None:
    """Join the folds' scores and write the highest-recall threshold at precision >= PASS_PRECISION to DEV."""
    dets, rings, _ = _prepare(split_path, cands_path=cands_path)
    tr = {(d["dot"], d["x"], d["y"]): d for d in dets if not d["test"]}
    for k in range(FOLDS):
        for s in json.load(open(WORK + f"dino_ft_fold{k}.json")):
            tr[(s["dot"], s["x"], s["y"])]["p"] = s["p"]
    curve = _curve(list(tr.values()), rings=[r for r in rings if r["test"] is False])
    for q in curve[::2]:
        print(f"cv threshold {q[0]:.2f}: recall {q[1]:.2f}, precision {q[2]:.2f}, kept {q[3]}")
    best = max(curve, key=lambda q: (q[2] >= PASS_PRECISION, q[1]))
    json.dump({"threshold": best[0], "curve": curve}, open(DEV, "w"))
    print(f"chosen threshold {best[0]:.2f}")


# the author's 2026-12-02 blind relabel rings lying in a held-out view, in _curve's ring shape.
def _relabel_rings(views: dict, *, test_dots: set[str]) -> list[dict]:
    src = {v["view"]: v["source"] for v in json.load(open("data/new-views-relabel.json"))}
    rows = [r for r in csv.DictReader(open("data/ring-confirm-relabel.csv")) if r["lat"] and src[r["dot"]] in test_dots]
    rings = [{"lat": float(r["lat"]), "lon": float(r["lon"]), "diameter_m": float(r["diameter_m"])} for r in rows]
    return [
        r | {"m": _xy(r["lat"], r["lon"])}
        for r in rings
        if any(_pixel(views[d], lat=r["lat"], lon=r["lon"]) for d in test_dots)
    ]


def test(split_path: str, cands_path: str) -> None:
    """Fit on every training cluster, score the held-out clusters once at DEV's threshold, then the relabel read."""
    t = json.load(open(DEV))["threshold"]
    dets, rings, views = _prepare(split_path, cands_path=cands_path)
    tr = [d for d in dets if not d["test"]]
    net = _fit(
        *_train_rows(tr, rings=[r for r in rings if r["test"] is False], views=views, dots={d["dot"] for d in tr})
    )
    te = [d for d in dets if d["test"]]
    _predict(net, dets=te)
    json.dump([{k: d[k] for k in ("dot", "x", "y", "r", "p")} for d in te], open(SCORED, "w"))
    for name, part, rs in _halves(te, te_rings=[r for r in rings if r["test"]], views=views):
        q = next(q for q in _curve(part, rings=rs) if q[0] == t)
        print(
            f"{name}: threshold {t:.2f}; held-out rings {len(rs)}, kept {q[3]}; recall {q[1]:.2f}, precision {q[2]:.2f}"
        )
        if name == "all":
            print(f"kill criterion passes (recall >= {PASS_RECALL} at precision >= {PASS_PRECISION}): "
                  f"{q[1] >= PASS_RECALL and q[2] >= PASS_PRECISION}")  # fmt: skip
    src = {v["source"] for v in json.load(open("data/new-views-relabel.json"))}
    dots = {d["dot"] for d in te} & src
    rs = _relabel_rings(views, test_dots=dots)
    q = next(q for q in _curve([d for d in te if d["dot"] in dots], rings=rs) if q[0] == t)
    print(
        f"relabel read ({len(dots)} held-out views, {len(rs)} relabel rings): recall {q[1]:.2f}, precision {q[2]:.2f}"
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    steps = {"fetch": (fetch, 1), "time": (time_unit, 2), "fold": (fold, 3), "pick": (pick, 2), "test": (test, 2)}
    ok = bool(a) and a[0] in steps and len(a) == 1 + steps[a[0]][1]
    steps[a[0]][0](*a[1:]) if ok else sys.exit(__doc__.splitlines()[2])
