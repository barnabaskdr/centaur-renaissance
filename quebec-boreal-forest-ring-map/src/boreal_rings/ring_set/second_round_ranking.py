"""Rank annulus_cnn_census.py's candidates on new views for the second label round, by its CNN on every labelled view.

For session calls by number (candidate_number_sheets.py) and the author's confirm page; no detector is scored. Usage:
second_round_ranking.py NEW_VIEWS_JSON CANDS_OUT RANKED_OUT, after lidar_canopy_views.py."""

import json
import os
import sys

import torch

from boreal_rings.detectors import annulus_cnn_census as census

TOP = 8  # candidates drawn per view for the session's calls
EPOCHS = (
    10  # annulus_cnn_census.py's 150 take hours on every labelled view; this model only orders candidates for labelling
)


def main() -> None:
    """Write every new view's candidates, then the top TOP per view by CNN probability."""
    new = {
        v["view"]: {"lat": v["lat"], "lon": v["lon"], "verdict": "ring"}
        for v in json.load(open(sys.argv[1]))
        if os.path.exists(f"data/lidar-h/{v['view']}.png")  # lidar_canopy_views.py skips views with no lidar
    }
    torch.set_num_threads(8)  # as census.main
    vars(census)["EPOCHS"] = EPOCHS
    old = census._views()
    if not os.path.exists(sys.argv[2]):
        vars(census)["_views"] = lambda: new  # census.cands reads the view list through this call
        census.cands(sys.argv[2])
        vars(census)["_views"] = lambda: old
    sp = {d: {"cluster": 0, "test": False} for d, v in old.items() if v["verdict"] in ("ring", "none")}
    split = "work/round2-split.json"  # not .yaml: tidy links that back as tracked
    json.dump({"views": sp}, open(split, "w"))  # census._prepare reads it with yaml.safe_load, which parses JSON
    dets, rings, views, imgs = census._prepare(split, cands_path="work/cands5.json")
    net = census._fit(*census._train_rows(dets, rings=rings, views=views, dots=set(sp)), imgs)
    cands = json.load(open(sys.argv[2]))
    imgs_new = {d: census._img(d) for d in new}
    census._predict(net, dets=cands, imgs=imgs_new)
    ranked = []
    for d in sorted(new):
        top = sorted((c for c in cands if c["dot"] == d), key=lambda c: -c["p"])[:TOP]
        ranked += [c | {"sectors": 15, "score": c["p"]} for c in top]
    json.dump(ranked, open(sys.argv[3], "w"))
    print(f"✅ {len(new)} views; {len(cands)} candidates; ranked {len(ranked)}")


if __name__ == "__main__":
    main()
