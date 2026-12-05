"""Summarise Giroux et al. 2001's Fig. 7, three theodolite radii read by eye at 300 dpi (about ±0.05 m): each radius's
soil-surface and mineral drop into the ring and the organic cover (soil minus mineral) inside, in and outside it.
Density is the paper's own class for that ring segment. Run from the probe folder: python -I -m
boreal_rings.published.giroux_trough_radii"""

from statistics import median

# circle: (radius, density, ring inner and outer edge in m from the centre, ((x m, soil m, mineral m), ...))
FIG7 = {
    "5": ("south", "low", 38.5, 81, ((0, 2.90, 2.30), (10, 3.20, 2.85), (20, 3.95, 3.65), (30, 3.60, 3.20), (40, 3.35, 2.15), (50, 3.10, 1.40), (60, 3.20, 0.70), (70, 3.35, 0.60), (80, 3.00, 1.30), (90, 3.50, 2.00), (100, 4.10, 3.30), (110, 4.30, 3.90), (120, 4.95, 4.75), (130, 4.85, 4.65), (140, 5.10, 4.95))),
    "7": ("west", "low", 56, 72, ((0, 5.75, 5.50), (2, 5.75, 5.52), (12, 6.27, 6.00), (22, 6.38, 6.10), (32, 6.38, 5.98), (42, 6.25, 5.95), (52, 5.60, 5.35), (62, 4.88, 4.80), (72, 5.40, 4.95), (82, 6.18, 5.90), (92, 6.20, 5.97), (102, 6.18, 5.98), (112, 6.25, 5.92), (122, 6.25, 6.03), (132, 6.67, 6.43))),
    "6": ("south", "high", 31, 38.5, ((0, 2.75, 1.60), (6, 2.85, 1.93), (16, 3.00, 2.45), (26, 3.17, 2.57), (36, 3.15, 2.45), (46, 3.92, 3.03), (56, 2.88, 2.20), (66, 3.00, 2.30), (76, 3.05, 2.67), (86, 3.15, 2.30))),
}  # fmt: skip

for circle, (radius, density, a, b, pts) in FIG7.items():
    parts = {
        "inside": [p for p in pts if p[0] < a],
        "ring": [p for p in pts if a - 2 <= p[0] <= b + 2],
        "outside": [p for p in pts if p[0] > b + 2],
    }
    for i, kind in ((1, "soil"), (2, "mineral")):
        inside, low = median(p[i] for p in parts["inside"]), min(p[i] for p in parts["ring"])
        outside = median(p[i] for p in parts["outside"])
        print(f"circle {circle} {radius} ({density} density) {kind}: inside {inside:.2f}, ring low {low:.2f},"
              f" outside {outside:.2f}, drop from inside {inside - low:+.2f} m")  # fmt: skip
    cover = ", ".join(f"{k} {median(p[1] - p[2] for p in v):.2f} m" for k, v in parts.items())
    print(f"circle {circle} organic cover: {cover}, ring max {max(p[1] - p[2] for p in parts['ring']):.2f} m")
