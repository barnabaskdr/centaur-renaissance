"""Rank detect2 candidates with a classifier on radial-profile features, trained on the author's first 28 views
(his rings positive, every other candidate there negative); reports leave-one-view-out recall, then scores the rest.

Usage: rank.py  (run from the boreal-forest-ring-map folder)
"""

import json
import math

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

RHO = np.linspace(0.2, 1.8, 17)
ANG = np.linspace(0, 2 * np.pi, 24, endpoint=False)
_cache: dict[str, np.ndarray] = {}


def _img(dot: str) -> np.ndarray:
    if dot not in _cache:
        _cache[dot] = np.asarray(Image.open(f"data/lidar-h/{dot}.png").convert("L")).astype(float) / 255
    return _cache[dot]


def feats(dot: str, x: float, y: float, r: float) -> np.ndarray:
    """Radial profile (mean and spread over angles) normalised to the local surround, plus size and sector stats."""
    g = _img(dot)
    xs = np.clip((x + np.outer(RHO * r, np.cos(ANG))).astype(int), 0, g.shape[1] - 1)
    ys = np.clip((y + np.outer(RHO * r, np.sin(ANG))).astype(int), 0, g.shape[0] - 1)
    p = g[ys, xs]
    mu, sd = p.mean(1), p.std(1)
    z = (mu - mu.mean()) / (mu.std() + 1e-6)
    rim = p[7:10].min(0)
    side = np.minimum(p[3:5].mean(0), p[12:15].mean(0))
    agree = (rim < side - 0.02).mean()
    return np.concatenate([z, sd, [r, agree, (side - rim).mean(), mu.mean(), mu.std()]])


diff = json.load(open("data/barnabas-diff.json"))
truth = {k: [p for c in ("kept", "accepted_maybe", "new") for p in v[c]] for k, v in diff.items()}
c_his = json.load(open("data/cands2-his.json"))
X, y, grp = [], [], []
for c in c_his:
    pos = any(math.hypot(c["x"] - p[0], c["y"] - p[1]) < max(25, 0.6 * c["r"]) for p in truth[c["dot"]])
    X.append(feats(c["dot"], c["x"], c["y"], c["r"])), y.append(int(pos)), grp.append(c["dot"])
for dot, ps in truth.items():
    for p in ps:
        r = p[2] / 2 / 2.5 if p[2] > 60 else p[2]  # his rows carry diameter in m, Claude's radius in px
        X.append(feats(dot, p[0], p[1], max(20, r))), y.append(1), grp.append(dot)
X, y, grp = np.array(X), np.array(y), np.array(grp)
model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced")
hits, tot = {5: 0, 10: 0}, 0
for dot in sorted(set(grp)):
    tr = grp != dot
    model.fit(X[tr], y[tr])
    cs = [c for c in c_his if c["dot"] == dot]
    pr = model.predict_proba(np.array([feats(dot, c["x"], c["y"], c["r"]) for c in cs]))[:, 1] if cs else []
    order = [cs[i] for i in np.argsort(-np.array(pr))]
    for p in truth[dot]:
        tot += 1
        for k in hits:
            hits[k] += any(math.hypot(c["x"] - p[0], c["y"] - p[1]) < max(25, 0.6 * c["r"]) for c in order[:k])
print(f"📏 leave-one-view-out recall: top5 {hits[5]}/{tot}, top10 {hits[10]}/{tot}")
model.fit(X, y)
rest = json.load(open("data/cands2-rest.json"))
pr = model.predict_proba(np.array([feats(c["dot"], c["x"], c["y"], c["r"]) for c in rest]))[:, 1]
for c, q in zip(rest, pr):
    c["p"] = round(float(q), 3)
json.dump(rest, open("data/cands2-rest-ranked.json", "w"), indent=0)
print(f"✅ scored {len(rest)}; p>0.5: {int((pr > 0.5).sum())}, p>0.3: {int((pr > 0.3).sum())}")
