"""Rerun annulus_cnn_census.py's ring test with a linear probe on frozen Earth-observation embeddings.

DINOv3 canopy tokens, AlphaEarth 2024 squares or Clay v1.5 Esri tokens, pooled on each candidate's disc and rim; split
and rules are resnet_census.py's, frozen 2026-12-01. Args: dinov3|aef|clay time|embed|dev|test SPLIT CANDS."""

import functools
import json
import random
import sys
import time

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, PreTrainedModel

from boreal_rings.detectors.annulus_cnn_census import (
    PASS_PRECISION,
    PASS_RECALL,
    SEED,
    N,
    _curve,
    _halves,
    _prepare,
    _train_rows,
)
from boreal_rings.detectors.clay_encoder import Encoder

MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"
TILE, UP, FOLDS, C = 512, 2, 3, 1.0  # views upsampled x2 and run in 512 px tiles: 20 m patch tokens; L2 fixed unfitted
MEAN, STD = (0.430, 0.411, 0.296), (0.213, 0.156, 0.143)  # the SAT-493M normalisation from the DINOv3 model card
WORK = "work/"
AEF_GRIDS = WORK + "aef_out/aef_grids.npz"  # alphaearth_embedding_views.py's 2024 squares, 10 m
CLAY_CKPT = "clay/clay-v1.5.ckpt"
CLAY_TILE, CLAY_GSD = (
    256,
    2.5,
)  # Clay's 256 px chips, 8 px patches: 20 m tokens on esri_imagery_views.py's 2.5 m squares
LINZ = (89.96, 99.46, 89.51), (41.83, 36.96, 31.45), (0.635, 0.555, 0.465)  # Clay metadata.yaml's RGB aerial sensor
SOURCE = sys.argv[1] if len(sys.argv) > 1 else ""
FEATS, DEV, SCORED = (WORK + f"eo_{SOURCE}_{k}" for k in ("feats.npz", "dev.json", "test_scored.json"))
GPU = torch.device("mps")


# The view's DINOv3 patch tokens as a grid, one per 16 / UP view pixels (half precision: r 0.9999 to fp32).
def _dino_view(net: PreTrainedModel, *, img: np.ndarray) -> np.ndarray:
    side = -(-N * UP // TILE) * TILE
    t = torch.from_numpy(img).to(GPU, net.dtype)[None, None]
    t = torch.nn.functional.interpolate(t, size=N * UP, mode="bilinear")
    t = torch.nn.functional.pad(t, (0, side - N * UP, 0, side - N * UP), mode="reflect").expand(-1, 3, -1, -1)
    mean, std = (torch.tensor(v, device=GPU, dtype=net.dtype)[None, :, None, None] for v in (MEAN, STD))
    t = (t - mean) / std
    k, g = side // TILE, TILE // 16
    tiles = t.unfold(2, TILE, TILE).unfold(3, TILE, TILE).permute(0, 2, 3, 1, 4, 5).reshape(k * k, 3, TILE, TILE)
    with torch.no_grad():
        h = net(pixel_values=tiles).last_hidden_state[:, 1 + net.config.num_register_tokens :]
    h = h.reshape(k, k, g, g, -1).permute(4, 0, 2, 1, 3).reshape(-1, k * g, k * g)
    return h[:, : N * UP // 16, : N * UP // 16].float().cpu().numpy()


# Clay v1.5's large encoder from the checkpoint's tensors alone (no pickled objects).
def _clay_net() -> Encoder:
    net = Encoder(patch_size=8, dim=1024, depth=24, heads=16, dim_head=64, mlp_ratio=4)
    state = torch.load(CLAY_CKPT, map_location="cpu", weights_only=True)["state_dict"]
    net.load_state_dict(
        {k.removeprefix("model.encoder."): v for k, v in state.items() if k.startswith("model.encoder.")}
    )
    return net.to(GPU).eval()


# The view's Clay patch tokens as a grid, one per 8 px of esri_imagery_views.py's 1000 px square (20 m).
def _clay_view(net: Encoder, *, dot: str, lat: float, lon: float) -> np.ndarray:
    side = -(-N // CLAY_TILE) * CLAY_TILE
    rgb = np.asarray(Image.open(f"data/sat/{dot}.png").convert("RGB"), np.float32)
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(GPU)
    mean, std, waves = (torch.tensor(v, dtype=torch.float32, device=GPU) for v in LINZ)
    t = (t - mean[None, :, None, None]) / std[None, :, None, None]
    t = torch.nn.functional.pad(t, (0, side - N, 0, side - N), mode="reflect")
    k, g = side // CLAY_TILE, CLAY_TILE // 8
    tiles = t.unfold(2, CLAY_TILE, CLAY_TILE).unfold(3, CLAY_TILE, CLAY_TILE).permute(0, 2, 3, 1, 4, 5)
    tiles = tiles.reshape(k * k, 3, CLAY_TILE, CLAY_TILE)
    a, b = np.radians(lat), np.radians(lon)
    cube = {
        "pixels": tiles,
        "time": torch.zeros(k * k, 4, device=GPU),  # the Esri capture date is unknown; Clay's docs allow zeros
        "latlon": torch.tensor([[np.sin(a), np.cos(a), np.sin(b), np.cos(b)]], dtype=torch.float32, device=GPU).expand(
            k * k, -1
        ),
        "gsd": torch.tensor(CLAY_GSD, dtype=torch.float32, device=GPU),
        "waves": waves,
    }
    with torch.no_grad():
        h = net.run(cube)[:, 1:]
    h = h.reshape(k, k, g, g, -1).permute(4, 0, 2, 1, 3).reshape(-1, k * g, k * g)
    return h[:, : N // 8, : N // 8].float().cpu().numpy()


# The view's square of AlphaEarth's embedding from alphaearth_embedding_views.py's file, de-quantised, NaN where masked.
def _aef_view(dot: str) -> np.ndarray:
    raw = _aef_grids()[dot].astype(np.float32)
    return np.where(raw == -128, np.nan, (raw / 127.5) ** 2 * np.sign(raw))


@functools.cache
def _aef_grids() -> np.lib.npyio.NpzFile:
    return np.load(AEF_GRIDS)


# Mean of a view-wide feature grid inside each row's radius and on its rim out to 1.5 radii.
def _pool(rows: list[tuple], *, grid: np.ndarray) -> np.ndarray:
    c, side = grid.shape[0], grid.shape[1]
    s = side / N
    out = np.zeros((len(rows), 2 * c), np.float32)
    for i, (_, x, y, r) in enumerate(rows):
        lo_y, hi_y = max(0, int((y - 1.6 * r) * s)), min(side, int((y + 1.6 * r) * s) + 2)
        lo_x, hi_x = max(0, int((x - 1.6 * r) * s)), min(side, int((x + 1.6 * r) * s) + 2)
        yy, xx = np.mgrid[lo_y:hi_y, lo_x:hi_x] + 0.5
        d = np.hypot(xx - x * s, yy - y * s) / max(r * s, 0.75)
        win = grid[:, lo_y:hi_y, lo_x:hi_x]
        disc, rim = win[:, d <= 1], win[:, (d > 1) & (d <= 1.5)]
        out[i, :c] = np.nanmean(disc, 1) if disc.size else 0
        out[i, c:] = np.nanmean(rim, 1) if rim.size else out[i, :c]
    return np.nan_to_num(out)


# Pool each view's feature grid over its rows, in row order.
def _features(rows: list[tuple], views: dict, imgs: dict[str, np.ndarray]) -> np.ndarray:
    net = AutoModel.from_pretrained(MODEL).to(GPU).half().eval() if SOURCE == "dinov3" else None
    clay = _clay_net() if SOURCE == "clay" else None
    by_view: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_view.setdefault(r[0], []).append(i)
    out = None
    for k, (dot, idx) in enumerate(sorted(by_view.items())):
        img = imgs.pop(dot)  # freed as it goes: memguard kills a tree past 4 GB under memory pressure
        if clay is not None:
            grid = _clay_view(clay, dot=dot, lat=views[dot]["lat"], lon=views[dot]["lon"])
        else:
            grid = _dino_view(net, img=img) if net is not None else _aef_view(dot)
        f = _pool([rows[i] for i in idx], grid=grid)
        out = np.zeros((len(rows), f.shape[1]), np.float16) if out is None else out
        out[idx] = f
        print(f"{k + 1}/{len(by_view)} views", flush=True) if k % 50 == 0 else None
    return out if out is not None else np.zeros((0, 0), np.float16)


# Every candidate, then every training ring's labelled position in every training view that holds it.
def _rows(split_path: str, *, cands_path: str) -> tuple[list[dict], list[dict], dict, dict, list[tuple]]:
    dets, rings, views, imgs = _prepare(split_path, cands_path=cands_path)
    tr_dots = {d["dot"] for d in dets if not d["test"]}
    pos, _ = _train_rows([], rings=[r for r in rings if r["test"] is False], views=views, dots=tr_dots)
    return dets, rings, views, imgs, [(d["dot"], d["x"], d["y"], d["r"]) for d in dets] + pos


def time_unit(split_path: str, cands_path: str) -> None:
    """Time feature extraction on two views and print rows per second."""
    _, _, views, imgs, rows = _rows(split_path, cands_path=cands_path)
    one = [r for r in rows if r[0] in {rows[0][0], rows[-1][0]}]  # two views
    t0 = time.time()
    _features(one, views, imgs)
    print(f"{len(rows)} rows; {len(one) / (time.time() - t0):.0f} rows/s")


def embed(split_path: str, cands_path: str) -> None:
    """Extract every candidate's features and save them."""
    _, _, views, imgs, rows = _rows(split_path, cands_path=cands_path)
    np.savez(FEATS, x=_features(rows, views, imgs), n=len(rows))


def _data(split_path: str, *, cands_path: str) -> tuple[list[dict], list[dict], dict, np.ndarray, np.ndarray, list]:
    dets, rings, views, _, rows = _rows(split_path, cands_path=cands_path)
    x = np.load(FEATS)["x"]  # float16 as stored; _fit and _score cast the rows they use, under memguard's 4 GB
    if not len(x) == len(rows):
        raise ValueError("features were embedded from another split or candidate file")
    return dets, rings, views, x[: len(dets)], x[len(dets) :], rows[len(dets) :]


# Positives: matched candidates plus labelled positions; negatives: every other candidate, in the fitted views.
def _fit(dets: list[dict], xd: np.ndarray, xl: np.ndarray, label_rows: list, dots: set[str]) -> Pipeline:
    on = np.array([d["dot"] in dots for d in dets])
    y = np.array([d["pos"] for d in dets])[on].astype(int)
    lab = np.array([r[0] in dots for r in label_rows], bool)
    x = np.concatenate([xd[on], xl[lab]]).astype(np.float32)
    y = np.concatenate([y, np.ones(lab.sum(), int)])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    return make_pipeline(StandardScaler(copy=False), clf).fit(x, y)


def _score(model: Pipeline, *, x: np.ndarray, rows: list[int]) -> np.ndarray:
    return np.concatenate([model.predict_proba(x[rows[k : k + 20000]].astype(np.float32))[:, 1]
                           for k in range(0, len(rows), 20000)])  # fmt: skip


def dev(split_path: str, cands_path: str) -> None:
    """Grouped FOLDS-fold CV over the training clusters, as resnet_census.py; write the threshold its rule picks."""
    dets, rings, _, xd, xl, label_rows = _data(split_path, cands_path=cands_path)
    idx = [i for i, d in enumerate(dets) if not d["test"]]
    tr = [dets[i] for i in idx]
    cl = sorted({d["cluster"] for d in tr})
    random.Random(SEED).shuffle(cl)
    for k in range(FOLDS):
        hold = set(cl[k::FOLDS])
        model = _fit(dets, xd, xl, label_rows, {d["dot"] for d in tr if d["cluster"] not in hold})
        ho = [i for i in idx if dets[i]["cluster"] in hold]
        for i, p in zip(ho, _score(model, x=xd, rows=ho), strict=False):
            dets[i]["p"] = float(p)
        print(f"fold {k} done", flush=True)
    curve = _curve(tr, rings=[r for r in rings if r["test"] is False])
    for q in curve[::2]:
        print(f"cv threshold {q[0]:.2f}: recall {q[1]:.2f}, precision {q[2]:.2f}, kept {q[3]}")
    best = max(curve, key=lambda q: (q[2] >= PASS_PRECISION, q[1]))
    json.dump({"threshold": best[0], "curve": curve}, open(DEV, "w"))
    print(f"chosen threshold {best[0]:.2f}")


def test(split_path: str, cands_path: str) -> None:
    """Fit on every training cluster and score the held-out clusters once at DEV's threshold."""
    t = json.load(open(DEV))["threshold"]
    dets, rings, views, xd, xl, label_rows = _data(split_path, cands_path=cands_path)
    model = _fit(dets, xd, xl, label_rows, {d["dot"] for d in dets if not d["test"]})
    te_i = [i for i, d in enumerate(dets) if d["test"]]
    for i, p in zip(te_i, _score(model, x=xd, rows=te_i), strict=False):
        dets[i]["p"] = float(p)
    te, te_rings = [dets[i] for i in te_i], [r for r in rings if r["test"]]
    json.dump([{k: d[k] for k in ("dot", "x", "y", "r", "p")} for d in te], open(SCORED, "w"))
    for name, part, rs in _halves(te, te_rings=te_rings, views=views):
        for q in _curve(part, rings=rs):
            if q[0] == t:
                print(f"{name}: threshold {t:.2f}; held-out rings {len(rs)}, kept {q[3]}; "
                      f"recall {q[1]:.2f}, precision {q[2]:.2f}")  # fmt: skip
                if name == "all":
                    print(f"kill criterion passes (recall >= {PASS_RECALL} at precision >= {PASS_PRECISION}): "
                          f"{q[1] >= PASS_RECALL and q[2] >= PASS_PRECISION}")  # fmt: skip


if __name__ == "__main__":
    steps = {"time": time_unit, "embed": embed, "dev": dev, "test": test}
    ok = len(sys.argv) == 5 and SOURCE in ("dinov3", "aef", "clay") and sys.argv[2] in steps
    usage = "usage: embedding_linear_probe.py dinov3|aef|clay time|embed|dev|test SPLIT CANDS"
    steps[sys.argv[2]](sys.argv[3], sys.argv[4]) if ok else sys.exit(usage)
