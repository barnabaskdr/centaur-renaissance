"""Second label round: census.py's annulus candidates on the new views, ranked by its CNN fitted on every labelled
view, for session calls by number (vsheets.py) and the author's confirm page. Labels only; no detector is scored here.
Usage: round2.py NEW_VIEWS_JSON CANDS_OUT RANKED_OUT  (run from the probe folder, after lidar_view.py on the views)"""

import json
import os
import sys

from scripts import census
import torch

TOP = 8  # candidates drawn per view for the session's calls
EPOCHS = 10  # census.py's 150 take hours on every labelled view; this model only orders candidates for labelling


def main() -> None:
    """Write every new view's candidates, then the top TOP per view by CNN probability."""
    new = {
        v["view"]: {"lat": v["lat"], "lon": v["lon"], "verdict": "ring"}
        for v in json.load(open(sys.argv[1]))
        if os.path.exists(f"data/lidar-h/{v['view']}.png")  # lidar_view.py skips views with no lidar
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
    dets, rings, views, imgs = census._prepare(split, "work/cands5.json")
    net = census._fit(*census._train_rows(dets, rings, views, set(sp)), imgs)
    cands = json.load(open(sys.argv[2]))
    imgs_new = {d: census._img(d) for d in new}
    census._predict(net, cands, imgs_new)
    ranked = []
    for d in sorted(new):
        top = sorted((c for c in cands if c["dot"] == d), key=lambda c: -c["p"])[:TOP]
        ranked += [c | {"sectors": 15, "score": c["p"]} for c in top]
    json.dump(ranked, open(sys.argv[3], "w"))
    print(f"✅ {len(new)} views; {len(cands)} candidates; ranked {len(ranked)}")


if __name__ == "__main__":
    main()
