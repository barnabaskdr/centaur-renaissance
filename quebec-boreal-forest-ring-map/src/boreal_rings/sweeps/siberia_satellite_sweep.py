"""Sweep wide Siberian areas for ring candidates in coarse Esri imagery: a ResNet-18 chip ranker trained on the Quebec
ring labels (negatives from views rated empty, Siberian ones included) scores zoom-14 tiles resampled to 6 m/px; the
top sites become sharp 2.5 km views for lidar_confirm_page.py's satellite page, the ranker's circles drawn on.
Usage: siberia_satellite_sweep.py train | check | sweep | shortlist OUT_JSON LABELS_JSON  (from the probe folder)"""

import csv
import glob
import io
import json
import math
import random
import sqlite3
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from boreal_rings.sources import esri_imagery_views as sat_views

WORK = Path("work/sweep")
OUT = Path("results/sweep")
Z, M_PX, CHIP, NET_PX = 14, 6.0, 64, 128  # 64 px of 6 m = 384 m, room for a median 150 m ring and its surround
SEED, EPOCHS, LR, NEG_PER_POS = 20261124, 12, 1e-4, 6
STRIDE = 24  # sweep step in 6 m px (144 m), under a ring's median diameter
MARK_HALF_KM, VIEW_HALF_KM = 25.0, 7.5  # sweep half-width around each marked t-view, and around every other t-view
TOP_SITES, SITE_GAP_KM = 96, 2.5  # shortlist size, and the minimum gap so no two views overlap
GPU = torch.device("mps")
_db_lock = threading.Lock()


def _db() -> sqlite3.Connection:
    WORK.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(WORK / "z14.sqlite", check_same_thread=False)
    db.execute("create table if not exists t (x int, y int, img blob, primary key (x, y))")
    return db


DB = _db()


def _fetch(xy: tuple[int, int]) -> None:
    with _db_lock:
        if DB.execute("select 1 from t where x=? and y=?", xy).fetchone():
            return
    url = sat_views.URL.format(z=Z, y=xy[1], x=xy[0])
    req = urllib.request.Request(url, headers={"User-Agent": "ring-check/1"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                blob = r.read()
            break
        except OSError:
            continue
    else:
        return
    with _db_lock:
        DB.execute("insert or replace into t values (?, ?, ?)", (*xy, blob))


def _world_px(lat: float, *, lon: float) -> tuple[float, float]:
    n = 256 * 2**Z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def _tiles(lat: float, lon: float, half_m: float) -> list[tuple[int, int]]:
    dlat, dlon = half_m / 111320, half_m / (111320 * math.cos(math.radians(lat)))
    x0, y0 = _world_px(lat + dlat, lon=lon - dlon)
    x1, y1 = _world_px(lat - dlat, lon=lon + dlon)
    return [
        (x, y) for y in range(int(y0 // 256), int(y1 // 256) + 1) for x in range(int(x0 // 256), int(x1 // 256) + 1)
    ]


def fetch(areas: list[tuple[float, float, float]]) -> None:
    """Cache every zoom-14 tile the (lat, lon, half_m) squares touch."""
    need = sorted({t for a in areas for t in _tiles(*a)})
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, _ in enumerate(pool.map(_fetch, need)):
            if i % 2000 == 0:
                print(f"tiles {i}/{len(need)}", flush=True)
    DB.commit()


def mosaic(lat: float, lon: float, half_m: float) -> np.ndarray:
    """Return the square around (lat, lon) as an RGB array at M_PX metres a pixel, north up (missing tiles black)."""
    dlat, dlon = half_m / 111320, half_m / (111320 * math.cos(math.radians(lat)))
    x0, y0 = _world_px(lat + dlat, lon=lon - dlon)
    x1, y1 = _world_px(lat - dlat, lon=lon + dlon)
    tiles = _tiles(lat, lon, half_m)
    ox, oy = tiles[0][0] * 256, tiles[0][1] * 256
    canvas = Image.new("RGB", ((tiles[-1][0] + 1) * 256 - ox, (tiles[-1][1] + 1) * 256 - oy))
    for x, y in tiles:
        row = DB.execute("select img from t where x=? and y=?", (x, y)).fetchone()
        if row:
            canvas.paste(Image.open(io.BytesIO(row[0])).convert("RGB"), (x * 256 - ox, y * 256 - oy))
    side = round(2 * half_m / M_PX)
    crop = canvas.crop((round(x0 - ox), round(y0 - oy), round(x1 - ox), round(y1 - oy)))
    return np.asarray(crop.resize((side, side), Image.Resampling.LANCZOS))


# Return one Siberian set's views (siberia "", "2" or "3"), or with siberia None every Quebec view by name.
def _views(siberia: str | None) -> dict[str, dict]:
    if siberia is not None:
        return {v["view"]: v for v in json.load(open(f"data/new-views-siberia{siberia}.json"))}
    found = {
        r["dot"]: {"lat": float(r["lat"]), "lon": float(r["lon"])} for r in csv.DictReader(open("data/priors.csv"))
    }
    for f in glob.glob("data/new-views*.json"):
        if "siberia" not in f:  # Siberian sets reuse Quebec names (s, t), so each is read only by its own file
            found |= {v["view"]: {"lat": float(v["lat"]), "lon": float(v["lon"])} for v in json.load(open(f))}
    return found


def _marks() -> list[dict]:
    rows = csv.DictReader(open("results/labels/ring-siberia-3.csv"))
    return [r for r in rows if r["verdict"] == "ring"]


# Return Quebec ring labels and empty views; Siberian empty views (all but the marked ones) are negatives too.
def _training() -> tuple[list[dict], list[dict]]:
    rings = [r for r in json.load(open("data/ring-labels.json")) if r["lon"] < 0]
    verdicts: dict[str, set] = {}
    for f in glob.glob("data/lidar-labels*.json"):
        for k, v in json.load(open(f)).items():
            verdicts.setdefault(k, set()).add(v["verdict"])
    views, marked = _views(siberia=None), {m["dot"] for m in _marks()}
    empty = [
        views[k] | {"view": k} for k, v in verdicts.items() if v == {"none"} and k in views and views[k]["lon"] < 0
    ]
    for n in ("", "2", "3"):
        sib = _views(siberia=n)
        empty += [
            sib[k] | {"view": f"sib{n}-{k}"} for k in json.load(open(f"data/sat-blank-sib{n}.json")) if k not in marked
        ]
    return rings, empty


def _chip(img: np.ndarray, cx: float, cy: float) -> np.ndarray | None:
    x, y = round(cx - CHIP / 2), round(cy - CHIP / 2)
    if x < 0 or y < 0 or x + CHIP > img.shape[1] or y + CHIP > img.shape[0]:
        return None
    c = img[y : y + CHIP, x : x + CHIP]
    return None if (c.sum(axis=2) == 0).mean() > 0.2 else c


def _tensor(chips: list[np.ndarray]) -> torch.Tensor:
    t = torch.tensor(np.stack(chips), dtype=torch.float32).permute(0, 3, 1, 2) / 255
    t = torch.nn.functional.interpolate(t, size=NET_PX, mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (t - mean) / std


# Return positive chips (four rotations, two mirror states, small jitter) and negative chips with their groups.
def _samples(rings: list[dict], *, empty: list[dict], rng: random.Random) -> tuple[list, list]:
    pos, neg = [], []
    half = 700.0
    for r in rings:
        img = mosaic(r["lat"], r["lon"], half)
        c = half / M_PX
        for k in range(8):
            ch = _chip(img, c + rng.uniform(-4, 4), c + rng.uniform(-4, 4))
            if ch is not None:
                ch = np.rot90(ch, k % 4)
                pos.append((np.ascontiguousarray(ch[:, ::-1] if k >= 4 else ch), r["dot"]))
    for v in empty:
        img = mosaic(v["lat"], v["lon"], 1250.0)
        for _ in range(NEG_PER_POS * 2):
            ch = _chip(img, rng.uniform(CHIP, img.shape[1] - CHIP), rng.uniform(CHIP, img.shape[0] - CHIP))
            if ch is not None:
                neg.append((ch, v["view"]))
    return pos, neg


def _net() -> torch.nn.Module:
    torch.manual_seed(SEED)
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Linear(512, 1)
    return net.to(GPU)


def _fit(pos: list, neg: list) -> torch.nn.Module:
    net, rng = _net(), random.Random(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    data = [(c, 1.0) for c, _ in pos] + [(c, 0.0) for c, _ in neg]
    weight = torch.tensor(len(neg) / max(1, len(pos)), device=GPU)
    loss = torch.tensor(0.0)
    for epoch in range(EPOCHS):
        rng.shuffle(data)
        net.train()
        for i in range(0, len(data), 64):
            batch = data[i : i + 64]
            x = _tensor([c for c, _ in batch]).to(GPU)
            y = torch.tensor([t for _, t in batch], device=GPU)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), y, pos_weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {epoch + 1}/{EPOCHS} loss {loss.item():.3f}", flush=True)
    return net.eval()


@torch.no_grad()
def _score(net: torch.nn.Module, *, chips: list[np.ndarray]) -> np.ndarray:
    out = []
    for i in range(0, len(chips), 256):
        x = _tensor(chips[i : i + 256]).to(GPU)
        out.append(torch.sigmoid(net(x).squeeze(1)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def _area_list() -> list[tuple[float, float, float]]:
    views = json.load(open("data/new-views-siberia3.json"))
    marked = {m["dot"] for m in _marks()}
    return [(v["lat"], v["lon"], 1000 * (MARK_HALF_KM if v["view"] in marked else VIEW_HALF_KM)) for v in views]


def train() -> None:
    """Fetch the training tiles, hold out a third of the ring labels and empty views by group, report, then fit all."""
    rings, empty = _training()
    fetch([(r["lat"], r["lon"], 700.0) for r in rings] + [(v["lat"], v["lon"], 1250.0) for v in empty])
    rng = random.Random(SEED)
    pos, neg = _samples(rings, empty=empty, rng=rng)
    print(f"{len(pos)} positive chips from {len(rings)} rings, {len(neg)} negative chips from {len(empty)} views")
    groups = sorted({g for _, g in pos} | {g for _, g in neg})
    held = set(random.Random(SEED).sample(groups, len(groups) // 3))
    net = _fit([p for p in pos if p[1] not in held], [n for n in neg if n[1] not in held])
    hp = _score(net, chips=[c for c, g in pos if g in held][::8])  # one unrotated chip per held-out ring
    hn = _score(net, chips=[c for c, g in neg if g in held])
    cut = float(np.quantile(hn, 0.99))
    report = {
        "held_rings": len(hp),
        "held_negative_chips": len(hn),
        "recall_at_1pct_false_alarm": round(float((hp > cut).mean()), 3),
        "recall_at_0.1pct_false_alarm": round(float((hp > np.quantile(hn, 0.999)).mean()), 3),
    }
    print(json.dumps(report))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "holdout.json").write_text(json.dumps(report, indent=1))
    net = _fit(pos, neg)
    torch.save(net.state_dict(), WORK / "ranker.pt")


def _load() -> torch.nn.Module:
    net = _net()
    net.load_state_dict(torch.load(WORK / "ranker.pt", map_location=GPU))
    return net.eval()


def _scan(net: torch.nn.Module, *, lat: float, lon: float, half_m: float) -> list[dict]:
    img = mosaic(lat, lon, half_m)
    spots = [
        (x, y)
        for y in range(CHIP // 2, img.shape[0] - CHIP // 2, STRIDE)
        for x in range(CHIP // 2, img.shape[1] - CHIP // 2, STRIDE)
    ]
    kept = [(s, c) for s in spots if (c := _chip(img, *s)) is not None]
    scores = _score(net, chips=[c for _, c in kept])
    side = img.shape[0]
    dlat, dlon = half_m / 111320, half_m / (111320 * math.cos(math.radians(lat)))
    return [
        {"lat": lat + dlat * (1 - 2 * y / side), "lon": lon + dlon * (2 * x / side - 1), "score": float(p)}
        for ((x, y), _), p in zip(kept, scores, strict=False)
    ]


def check() -> None:
    """Report where his two Siberian marks rank inside their own 2.5 km views; they were not trained on."""
    net, views = _load(), _views(siberia="3")
    for m in _marks():
        v = views[m["dot"]]
        pad = 1250.0 + CHIP * M_PX / 2  # windows centred out to the view's edge, so a mark near it has one
        fetch([(v["lat"], v["lon"], pad)])
        hits = [h for h in _scan(net, lat=v["lat"], lon=v["lon"], half_m=pad) if _inside(h, v=v, half_m=1250.0)]
        near = max(h["score"] for h in hits if _km(h, b={"lat": float(m["lat"]), "lon": float(m["lon"])}) < 0.15)
        rank = sum(h["score"] > near for h in hits) + 1
        print(f"{m['dot']}: mark scores {near:.3f}, rank {rank} of {len(hits)} windows in its view")


def _inside(h: dict, *, v: dict, half_m: float) -> bool:
    return (
        abs(h["lat"] - v["lat"]) * 111320 <= half_m
        and abs(h["lon"] - v["lon"]) * 111320 * math.cos(math.radians(v["lat"])) <= half_m
    )


def _km(a: dict, *, b: dict) -> float:
    dy = (a["lat"] - b["lat"]) * 111.32
    dx = (a["lon"] - b["lon"]) * 111.32 * math.cos(math.radians(a["lat"]))
    return math.hypot(dx, dy)


def sweep() -> None:
    """Score every window of the sweep areas and write the hits above 0.5 to OUT/hits.jsonl."""
    areas, net = _area_list(), _load()
    fetch(areas)
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT / "hits.jsonl", "w") as f:
        for i, (lat, lon, half) in enumerate(areas):
            for h in _scan(net, lat=lat, lon=lon, half_m=half):
                n += 1
                if h["score"] > 0.5:
                    f.write(json.dumps(h | {"area": i}) + "\n")
            print(f"area {i + 1}/{len(areas)}", flush=True)
    print(f"✅ {n} windows scored → {OUT / 'hits.jsonl'}")


def shortlist() -> None:
    """Pick the TOP_SITES best sites at least SITE_GAP_KM apart and write their views and the ranker's calls."""
    hits = sorted((json.loads(line) for line in open(OUT / "hits.jsonl")), key=lambda h: -h["score"])
    sites: list[dict] = []
    for h in hits:
        if all(_km(h, b=s) >= SITE_GAP_KM for s in sites):
            sites.append(h)
        if len(sites) == TOP_SITES:
            break
    random.Random(SEED).shuffle(sites)
    views, labels, px_m = [], {}, 2 * sat_views.HALF_M / sat_views.N
    for i, s in enumerate(sites):
        name = f"x{i:03d}"
        calls = [h for h in hits if _km(h, b=s) < 1.1 and h["score"] >= 0.9]
        rings = []
        for h in calls:
            px = (h["lon"] - s["lon"]) * 111320 * math.cos(math.radians(s["lat"])) / px_m + sat_views.N / 2
            py = (s["lat"] - h["lat"]) * 111320 / px_m + sat_views.N / 2
            if all(math.hypot(px - r[0], py - r[1]) > 40 for r in rings):
                rings.append([round(px), round(py), round(75 / px_m)])
        views.append(
            {"view": name, "lat": round(s["lat"], 5), "lon": round(s["lon"], 5), "score": round(s["score"], 4)}
        )
        labels[name] = {"verdict": "unsure" if rings else "none", "rings": rings[:6]}
    json.dump(views, open(sys.argv[2], "w"), indent=1)
    json.dump(labels, open(sys.argv[3], "w"))
    print(
        f"✅ {len(views)} sites → {sys.argv[2]}; run esri_imagery_views.py on it, then lidar_confirm_page.py {sys.argv[3]} … sat"
    )


if __name__ == "__main__":
    {"train": train, "check": check, "sweep": sweep, "shortlist": shortlist}[sys.argv[1]]()
