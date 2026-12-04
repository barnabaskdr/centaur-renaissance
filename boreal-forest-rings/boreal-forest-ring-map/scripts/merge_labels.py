"""Merge the author's 28 reviewed views (barnabas-diff.json) with the session's crop calls on the ranked candidates
of the other views into data/lidar-labels2.json; his rings keep his verdicts, the session's are green or maybe.

Usage: merge_labels.py  (run from the boreal-forest-ring-map folder; the yes/maybe indices are into data/top-rest.json)
"""

import csv
import json
import math

YES = {4, 13, 14, 30, 54, 65, 106, 115, 117}
MAYBE = {
    0,
    1,
    2,
    3,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    15,
    16,
    18,
    19,
    20,
    21,
    24,
    26,
    27,
    28,
    31,
    32,
    33,
    35,
    36,
    39,
    40,
    41,
    47,
    50,
    51,
    52,
    57,
    59,
    60,
    61,
    63,
    64,
    66,
    68,
    70,
    73,
    77,
    78,
    81,
    85,
    89,
    90,
    93,
    95,
    99,
    100,
    101,
    102,
    103,
    105,
    112,
    114,
    119,
    122,
    123,
    124,
    125,
    129,
    135,
    136,
    138,
    139,
    140,
    143,
    144,
    145,
    146,
    148,
    149,
}
labels = json.load(open("data/lidar-labels.json"))
diff = json.load(open("data/barnabas-diff.json"))
his_verdict = {r["dot"]: r["verdict"] for r in csv.DictReader(open("data/ring-confirm.csv"))}
for dot, d in diff.items():
    rings = [p[:3] for p in d["kept"] + d["accepted_maybe"]] + [[p[0], p[1], round(p[2] / 2 / 2.5)] for p in d["new"]]
    labels[dot] = {"verdict": "ring" if rings else his_verdict[dot], "rings": rings, "his": True}
top = json.load(open("data/top-rest.json"))
for i, (dot, x, y, r) in enumerate(top):
    if i not in YES | MAYBE:
        continue
    lab = labels[dot]
    if any(math.hypot(x - p[0], y - p[1]) < max(25, 0.6 * r) for p in lab["rings"]):
        continue
    lab["rings"].append([x, y, r] if i in YES else [x, y, r, "maybe"])
    sure = [p for p in lab["rings"] if len(p) == 3]
    lab["verdict"] = "ring" if sure else "unsure"
json.dump(labels, open("data/lidar-labels2.json", "w"), indent=0)
n = {v: sum(lab["verdict"] == v for lab in labels.values()) for v in ("ring", "unsure", "none", "nodata")}
sure = sum(len([p for p in lab["rings"] if len(p) == 3]) for lab in labels.values())
maybe = sum(len([p for p in lab["rings"] if len(p) == 4]) for lab in labels.values())
print(f"✅ {n}; {sure} rings, {maybe} maybes")
