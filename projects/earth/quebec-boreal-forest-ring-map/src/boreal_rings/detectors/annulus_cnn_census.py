"""Ring detector test, frozen in probe.md: annulus candidates on every smoothed lidar view, a small CNN on rotated
size-normalised chips, and recall and precision over unique rings in held-out view clusters 3.5 km apart.
Usage: annulus_cnn_census.py split SPLIT [PRIOR] | cands CANDS | dev SPLIT CANDS | test SPLIT CANDS  (run from the probe
folder; SPLIT is a split YAML to write or read, PRIOR an earlier one whose held-out views stay held out)"""

import csv
import json
import math
import random
import sys

import numpy as np
import torch
import yaml
from PIL import Image
from scipy import fft
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

SEED, LINK_KM, TEST_SHARE, FOLDS = 20261111, 3.5, 1 / 3, 5
SEED_R2 = 20261116  # the round-two draw, over the clusters the round-one split did not already hold out
LINK_NEW_KM = 2.5  # views are 2.5 km wide, so centres that far apart share no ring; round two's lattice is 2.5 km,
# and linking it at LINK_KM collapses 464 views into 43 components, which no 1/3 draw can split
N, HALF_KM, PX_M = 1000, 1.25, 2.5  # views: 2.5 km EPSG:4326 squares at 1000 px
RADII = np.geomspace(14, 170, 23)  # px: 70-850 m diameter, the labelled range 85-810 m
PEAKS, MIN_SCORE = 600, 0.0
PASS_RECALL, PASS_PRECISION = 0.70, 0.50
CHIP, EPOCHS, BATCH, NEG_RATIO = 48, 150, 128, 16  # chip spans 3 radii
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)
THRESHOLD = 0.85  # frozen: the highest-recall one at precision >= 0.5 on a half-split of the training views
PAD = 1400
SCORED = "work/census_test_r2_scored.json"  # the held-out detections, so a later
# breakdown needs no refit


def _views() -> dict[str, dict]:
    verdict = {r["dot"]: r["verdict"] for r in csv.DictReader(open("data/ring-confirm-all.csv"))}
    pri: dict[str, dict] = {r["dot"]: r for r in csv.DictReader(open("data/priors.csv"))}
    pri |= {v["view"]: v for v in json.load(open("data/new-views.json"))}  # round two's off-dot views
    # rounds three on (t, u, f views) postdate every frozen test here, so they stay out of its view set
    return {
        d: {"lat": float(pri[d]["lat"]), "lon": float(pri[d]["lon"]), "verdict": v}
        for d, v in verdict.items()
        if d in pri
    }


def _km(lat: float, *, lon: float) -> tuple[float, float]:
    return lon * 111.2 * math.cos(math.radians(49.8)), lat * 111.2


def split(out: str, prior: str = "") -> None:
    """Cluster views by centre distance and draw the seeded held-out clusters, keeping PRIOR's held-out ones."""
    v = {d: x for d, x in _views().items() if x["verdict"] in ("ring", "none")}
    dots = sorted(v)
    xy = np.array([_km(v[d]["lat"], lon=v[d]["lon"]) for d in dots])
    dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    dot_pair = np.array([[d.startswith("d") for d in dots]])
    thr = np.where(dot_pair & dot_pair.T, LINK_KM, LINK_NEW_KM)  # round one's views overlap; round two's only touch
    n, lab = connected_components(csr_matrix(dist < thr))
    old = yaml.safe_load(open(prior))["views"] if prior else {}
    test: set[int] = {int(lab[i]) for i, d in enumerate(dots) if old.get(d, {}).get("test")}
    order = [c for c in range(n) if c not in test]
    random.Random(SEED_R2 if prior else SEED).shuffle(order)
    for c in order:
        if sum(lab[i] in test for i in range(len(dots))) >= TEST_SHARE * len(dots):
            break
        test.add(c)
    rows = {d: {"cluster": int(lab[i]), "test": bool(lab[i] in test)} for i, d in enumerate(dots)}
    seed = SEED_R2 if prior else SEED
    yaml.safe_dump({"seed": seed, "link_km": LINK_KM, "views": rows}, open(out, "w"), sort_keys=False)
    print(
        f"views {len(dots)} in {n} clusters; test {sum(r['test'] for r in rows.values())} views, {len(test)} clusters"
    )


def _img(dot: str) -> np.ndarray:
    folder = "data/lidar-h-new" if dot.startswith("n") else "data/lidar-h"  # round two wrote its views beside, not in
    return np.asarray(Image.open(f"{folder}/{dot}.png").convert("L")).astype(np.float32) / 255


def _kernel(r0: float, *, r1: float) -> np.ndarray:
    y, x = np.mgrid[-PAD // 2 : PAD // 2, -PAD // 2 : PAD // 2]
    d = np.hypot(x, y)
    k = ((d >= max(r0, 0)) & (d < r1)).astype(np.float32)
    return fft.rfft2(np.fft.ifftshift(k / k.sum()))


def cands(out: str) -> None:
    """Propose up to PEAKS annulus candidates per view (dark rim between lighter inside and outside), label-free."""
    ks = []
    for r in RADII:
        w = max(4.0, 0.08 * r)
        ks.append((_kernel(r - w, r1=r + w), _kernel(r - 3 * w, r1=r - 1.5 * w), _kernel(r + 1.5 * w, r1=r + 3 * w)))
    rows = []
    for dot, v in sorted(_views().items()):
        if v["verdict"] == "nodata":
            continue
        g = np.zeros((PAD, PAD), np.float32)
        g[:N, :N] = _img(dot)
        G = fft.rfft2(g)
        best, rad = np.full((N, N), -1.0, np.float32), np.zeros((N, N), np.float32)
        for r, (kr, ki, ko) in zip(RADII, ks, strict=False):
            ring, inner, outer = (fft.irfft2(G * k, s=g.shape)[:N, :N] for k in (kr, ki, ko))
            sc = np.minimum(inner, outer) - ring
            upd = sc > best
            best[upd], rad[upd] = sc[upd], r
        peaks = (best == maximum_filter(best, size=9)) & (best > MIN_SCORE)
        ys, xs = np.nonzero(peaks)
        top = sorted(zip(ys, xs, strict=False), key=lambda q: -best[q])[:PEAKS]
        rows += [
            {"dot": dot, "x": int(x), "y": int(y), "r": float(rad[y, x]), "score": float(best[y, x])} for y, x in top
        ]
        print(dot, len(top), flush=True)
    json.dump(rows, open(out, "w"))


def _xy(lat: float, lon: float) -> np.ndarray:
    return np.array([lon * 111_200 * math.cos(math.radians(49.8)), lat * 111_200])


def _frame(v: dict) -> tuple[float, float]:
    return HALF_KM / 111.2, HALF_KM / (111.2 * math.cos(math.radians(v["lat"])))


def _lonlat(v: dict, *, x: float, y: float) -> tuple[float, float]:
    dl, dx = _frame(v)
    return v["lat"] + dl - y / N * 2 * dl, v["lon"] - dx + x / N * 2 * dx


def _pixel(v: dict, *, lat: float, lon: float) -> tuple[float, float] | None:
    dl, dx = _frame(v)
    x, y = (lon - v["lon"] + dx) / (2 * dx) * N, (v["lat"] + dl - lat) / (2 * dl) * N
    return (x, y) if 0 <= x < N and 0 <= y < N else None


def _match(det: dict, *, ring: dict) -> bool:
    near = float(np.hypot(*(det["m"] - ring["m"]))) <= max(40.0, ring["diameter_m"] / 4)
    return near and 0.5 <= 2 * det["r"] * PX_M / ring["diameter_m"] <= 2


# Greedy suppression in falling p is threshold-free, so one pass gives recall and precision at every threshold.
def _curve(dets: list[dict], *, rings: list[dict]) -> list[tuple[float, float, float, int]]:
    m = np.array([d["m"] for d in dets])
    tree, dead, kept = KDTree(m), np.zeros(len(dets), bool), []
    for i in sorted(range(len(dets)), key=lambda i: -dets[i]["p"]):
        if not dead[i]:
            kept.append(dets[i])
            dead[tree.query_ball_point(m[i], max(40.0, dets[i]["r"] * PX_M))] = True
    rtree = KDTree(np.array([r["m"] for r in rings]))
    best = np.zeros(len(rings))
    true = np.zeros(len(kept), bool)
    for k, d in enumerate(kept):
        for j in rtree.query_ball_point(d["m"], 210.0):
            if _match(d, ring=rings[j]):
                true[k], best[j] = True, max(best[j], d["p"])
    p = np.array([d["p"] for d in kept])
    out = []
    for t in THRESHOLDS:
        on = p >= t
        out.append((float(t), float((best >= t).mean()), float(true[on].mean()) if on.any() else 0.0, int(on.sum())))
    return out


def _chip(g: np.ndarray, x: float, y: float, r: float, angle: float = 0.0) -> np.ndarray:
    t = np.linspace(-1.5, 1.5, CHIP) * r
    u, w = np.meshgrid(t, t)
    c, s = math.cos(angle), math.sin(angle)
    p = map_coordinates(g, [y + s * u + c * w, x + c * u - s * w], order=1, mode="reflect")
    return ((p - p.mean()) / (p.std() + 1e-3)).astype(np.float32)


def _net() -> torch.nn.Sequential:
    nn = torch.nn
    layers: list[torch.nn.Module] = []
    for a, b in ((1, 16), (16, 32), (32, 64)):
        layers += [nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*layers, nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(64, 1))  # fmt: skip


# Train on rotated, flipped and jittered chips, with NEG_RATIO fresh negatives per positive each epoch.
def _fit(pos: list[tuple], neg: list[tuple], imgs: dict[str, np.ndarray]) -> torch.nn.Sequential:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net = _net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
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
            out = net(torch.from_numpy(np.ascontiguousarray(np.array(xs)[:, None]))).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, torch.tensor(ys))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def _predict(net: torch.nn.Sequential, *, dets: list[dict], imgs: dict[str, np.ndarray]) -> None:
    with torch.no_grad():
        for b in range(0, len(dets), 2048):
            part = dets[b : b + 2048]
            ps = 0.0
            for a in (0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
                xs = np.array([_chip(imgs[d["dot"]], d["x"], d["y"], d["r"], a) for d in part])[:, None]
                ps = ps + torch.sigmoid(net(torch.from_numpy(xs)).squeeze(1)).numpy() / 4
            for d, p in zip(part, ps, strict=False):
                d["p"] = float(p)


def _prepare(split_path: str, *, cands_path: str) -> tuple[list[dict], list[dict], dict, dict]:
    views, sp = _views(), yaml.safe_load(open(split_path))["views"]
    rings = [r for r in json.load(open("data/ring-labels.json")) if r["dot"] in views]  # rounds one and two
    for r in rings:
        r["m"] = _xy(r["lat"], r["lon"])
        hosts = [d for d in sp if _pixel(views[d], lat=r["lat"], lon=r["lon"])]
        r["test"] = any(sp[d]["test"] for d in hosts) if hosts else None
    rtree = KDTree(np.array([r["m"] for r in rings]))
    dets = [c | sp[c["dot"]] for c in json.load(open(cands_path)) if c["dot"] in sp]
    for c in dets:
        c["m"] = _xy(*_lonlat(views[c["dot"]], x=c["x"], y=c["y"]))
        c["pos"] = any(_match(c, ring=rings[j]) for j in rtree.query_ball_point(c["m"], 210.0))
    imgs = {d: _img(d) for d in sp}
    return dets, rings, views, imgs


def _train_rows(dets: list[dict], *, rings: list[dict], views: dict, dots: set[str]) -> tuple[list, list]:
    pos = [(d["dot"], d["x"], d["y"], d["r"]) for d in dets if d["dot"] in dots and d["pos"]]
    for r in rings:
        for dot in dots:
            if (px := _pixel(views[dot], lat=r["lat"], lon=r["lon"])) is not None:
                pos.append((dot, px[0], px[1], max(14.0, r["diameter_m"] / 2 / PX_M)))
    neg = [(d["dot"], d["x"], d["y"], d["r"]) for d in dets if d["dot"] in dots and not d["pos"]]
    return pos, neg


# Out-of-fold p over the training clusters, and the highest-recall threshold at precision >= PASS_PRECISION.
def _threshold(tr: list[dict], *, rings: list[dict], views: dict, imgs: dict) -> tuple[float, list]:
    cl = sorted({d["cluster"] for d in tr})
    random.Random(SEED).shuffle(cl)
    for k in range(FOLDS):
        hold = set(cl[k::FOLDS])
        fit_dots = {d["dot"] for d in tr if d["cluster"] not in hold}
        fit_rings = [r for r in rings if r["test"] is False]
        net = _fit(*_train_rows(tr, rings=fit_rings, views=views, dots=fit_dots), imgs)
        _predict(net, dets=[d for d in tr if d["cluster"] in hold], imgs=imgs)
    curve = _curve(tr, rings=[r for r in rings if r["test"] is False])
    best = max(curve, key=lambda q: (q[2] >= PASS_PRECISION, q[1]))
    return best[0], curve


def dev(split_path: str, cands_path: str) -> None:
    """Grouped cross-validation on the training clusters only: generator recall, the PR curve and the threshold."""
    dets, rings, views, imgs = _prepare(split_path, cands_path=cands_path)
    tr = [d for d in dets if not d["test"]]
    tr_rings = [r for r in rings if r["test"] is False]
    for d in tr:
        d["p"] = 1.0
    print(f"generator recall on {len(tr_rings)} train rings: {_curve(tr, rings=tr_rings)[0][1]:.2f}")
    t, curve = _threshold(tr, rings=rings, views=views, imgs=imgs)
    for q in curve[::2]:
        print(f"cv threshold {q[0]:.2f}: recall {q[1]:.2f}, precision {q[2]:.2f}, kept {q[3]}")
    print(f"chosen threshold {t:.2f}")


# The held-out set whole, then its on-dot and off-dot views apart, a ring going with the views that hold it.
def _halves(te: list[dict], *, te_rings: list[dict], views: dict) -> list[tuple[str, list[dict], list[dict]]]:
    out = [("all", te, te_rings)]
    for name, pre in (("on-dot", "d"), ("off-dot", "n")):
        dots = {d for d in views if d.startswith(pre)}
        rs = [r for r in te_rings if any(_pixel(views[d], lat=r["lat"], lon=r["lon"]) for d in dots if d in views)]
        part = [d for d in te if d["dot"].startswith(pre)]
        if rs and part:
            out.append((name, part, rs))
    return out


def test(split_path: str, cands_path: str) -> None:
    """Fit on every training cluster and score the held-out clusters once at the frozen THRESHOLD."""
    dets, rings, views, imgs = _prepare(split_path, cands_path=cands_path)
    tr = [d for d in dets if not d["test"]]
    t = THRESHOLD
    net = _fit(
        *_train_rows(tr, rings=[r for r in rings if r["test"] is False], views=views, dots={d["dot"] for d in tr}), imgs
    )
    te = [d for d in dets if d["test"]]
    _predict(net, dets=te, imgs=imgs)
    te_rings = [r for r in rings if r["test"]]
    json.dump([{k: d[k] for k in ("dot", "x", "y", "r", "p")} for d in te], open(SCORED, "w"))
    for name, dets, rs in _halves(te, te_rings=te_rings, views=views):
        for q in _curve(dets, rings=rs):
            if q[0] == t:
                print(f"{name}: threshold {t:.2f}; held-out rings {len(rs)}, kept {q[3]}; "
                      f"recall {q[1]:.2f}, precision {q[2]:.2f}")  # fmt: skip
                if name == "all":
                    print(f"kill criterion passes (recall >= {PASS_RECALL} at precision >= {PASS_PRECISION}): "
                          f"{q[1] >= PASS_RECALL and q[2] >= PASS_PRECISION}")  # fmt: skip


def main() -> None:
    """Dispatch the stage."""
    stage, a = sys.argv[1], sys.argv[2:]
    torch.set_num_threads(8)
    if stage == "split":
        split(a[0], a[1] if len(a) > 1 else "")
    elif stage == "cands":
        cands(a[0])
    elif stage == "dev":
        dev(a[0], a[1])
    else:
        test(a[0], a[1])


if __name__ == "__main__":
    main()
