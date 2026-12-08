"""Count the press supplement in data/sightings.yaml and draw out/fig/fig1_sites.png, the counted sites by storm.
Run from the probe folder; coordinates come from data/places.yaml and data/rethly_sites.yaml, borders from HistoGIS."""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import yaml

OUT = Path("out/fig")
# Label offset in points and alignment for towns whose names would collide with a neighbour or the frame.
NUDGE = {
    "Vác": ((4, 4), "left"),
    "Sárospatak": ((4, -10), "left"),
    "Rimaszombat": ((4, 4), "left"),
    "Losonc": ((-5, 4), "right"),
    "Esztergom": ((-5, -10), "right"),
    "Sátoraljaújhely": ((6, -3), "left"),
    "Kalocsa": ((-5, -10), "right"),
    "Kecskemét": ((-5, -10), "right"),
    "Kécske": ((4, 4), "left"),
    "Léva": ((4, -10), "left"),
    "Budapest": ((5, -10), "left"),
    "Eperjes": ((6, -3), "left"),
    "Liptószentmiklós": ((-5, 4), "right"),
    "Siklós": ((4, -10), "left"),
    "Ötömös": ((-5, -10), "right"),
    "Szeged": ((4, -10), "left"),
    "Sepsiszentgyörgy": ((-5, 5), "right"),
    "Tolcsva": ((-6, -9), "right"),
}
MARGIN = 0.2  # docs/boundary_rule.md: a site moves an edge only if at least this many degrees further south
# Lowest European entry per storm in Silverman's NSSDC catalogue, compared post hoc, not under docs/boundary_rule.md;
# latitudes are Wikipedia town centres.
SILVERMAN = {"1882-10-01": ("Florence", 43.77), "1892-08-11": ("Trieste", 45.65), "1898-09-08": ("Moulins", 46.57),
             "1903-10-30": ("Bamberg", 49.89), "1892-02-12": ("Villeneuve-sur-Allier", 46.66),
             "1905-11-14": ("Zemianske Podhradie", 48.85)}  # fmt: skip
# Okabe-Ito hues with a distinct marker each, so no storm is told from another by hue alone.
STYLES = [("#E69F00", "o"), ("#56B4E9", "s"), ("#009E73", "^"), ("#0072B2", "D"), ("#D55E00", "v"), ("#CC79A7", "P"),
          ("#000000", "X"), ("#999999", "h")]  # fmt: skip
BUDAPEST = (19.04, 47.50)
# HistoGIS 1881-1918 shapes: 9976 Hungary, 9975 Croatia-Slavonia, and 9963 "Fiume", whose larger ring is the
# Slavonian strip the other two leave out; all three are lands of the Hungarian crown.
BORDERS = [Path(f"dl/data/histogis/s{n}.json") for n in (9976, 9975, 9963)]
KM_PER_DEG_LAT = 111.2


def main() -> None:
    """Print the site, storm and own-town counts and draw Fig. 1."""
    rows = yaml.safe_load(Path("data/sightings.yaml").read_text(encoding="utf-8"))
    places = yaml.safe_load(Path("data/places.yaml").read_text(encoding="utf-8"))
    counted = [r for r in rows if r["counted"]]
    storms = sorted({(r["rank"], str(r["storm"]), r["aa"]) for r in counted})
    print(f"{len(counted)} counted sites in {len(storms)} storms; {len(rows) - len(counted)} catalogued, not counted")
    print(f"top ten: {sum(1 for s in storms if s[0] <= 10)} storms; ranks 11-40: {sum(1 for s in storms if s[0] > 10)}")
    for rank, onset, aa in storms:
        names = [r["place"] for r in counted if r["rank"] == rank]
        print(f"  rank {rank:2d} {onset} aa* {aa}: {len(names)} — {', '.join(names)}")
    own = [r for r in counted if r["report"] == "own"]
    own_storms = sorted({r["rank"] for r in own})
    print(
        f"own-town papers: {len(own)} sites in {len(own_storms)} storms, {sum(k <= 10 for k in own_storms)} in the "
        f"top ten; another town's paper: {len(counted) - len(own)} sites"
    )
    # Sensitivity: a report dated only "in recent days" could fall before onset; Brassó 1905's like one is uncounted.
    firm = [r for r in counted if r.get("dated") != "relative"]
    firm_storms = {r["rank"] for r in firm}
    firm_own = {r["rank"] for r in firm if r["report"] == "own"}
    print(
        f"without relatively dated reports ({', '.join(r['place'] for r in counted if r not in firm) or 'none'}): "
        f"{len(firm)} sites at {len({r['place'] for r in firm})} towns in {len(firm_storms)} storms; own-town "
        f"{sum(r['report'] == 'own' for r in firm)} sites in {len(firm_own)} storms, {sum(k <= 10 for k in firm_own)} "
        "in the top ten"
    )
    south = min(firm, key=lambda r: places[r["place"]]["lat"])
    print(f"  southernmost of those: {south['place']} {places[south['place']]['lat']:.1f} N")
    unplaced = sorted({r["place"] for r in counted if places.get(r["place"], {}).get("lat") is None})
    print(f"without coordinates: {', '.join(unplaced) or 'none'}")
    lats = [places[r["place"]]["lat"] for r in counted if places.get(r["place"], {}).get("lat") is not None]
    lons = [places[r["place"]]["lon"] for r in counted]
    print(f"latitude range {min(lats):.1f} to {max(lats):.1f} N, longitude {min(lons):.1f} to {max(lons):.1f} E")
    print(f"against Silverman's lowest European entry (margin {MARGIN}°):")
    for onset, (name, edge) in SILVERMAN.items():
        site = min((r for r in counted if str(r["storm"]) == onset), key=lambda r: places[r["place"]]["lat"])
        lat = places[site["place"]]["lat"]
        verdict = "moved" if edge - lat >= MARGIN else "not moved"
        print(f"  {onset} {name} {edge:.1f} N; {site['place']} {lat:.1f} N: {verdict}")

    OUT.mkdir(parents=True, exist_ok=True)
    rethly = yaml.safe_load(Path("data/rethly_sites.yaml").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    for path in BORDERS:
        for poly in json.loads(path.read_text(encoding="utf-8"))["geometry"]["coordinates"]:
            ring = poly[0]
            edge = "none" if path.stem == "s9963" else "#8a8a8a"
            ax.fill([x for x, _ in ring], [y for _, y in ring], facecolor="#f4f1ea", edgecolor=edge, lw=0.6, zorder=0)
    # A town with sites in two storms gets its markers side by side, 0.16° of longitude apart, labelled once
    ranks_at = {
        name: sorted({r["rank"] for r in counted if r["place"] == name}) for name in {r["place"] for r in counted}
    }
    labelled = set()
    for (rank, onset, aa), (colour, marker) in zip(storms, STYLES, strict=False):
        pts = [
            (
                places[r["place"]]["lon"]
                + 0.16 * (ranks_at[r["place"]].index(rank) - (len(ranks_at[r["place"]]) - 1) / 2),
                places[r["place"]]["lat"],
                r["place"],
            )
            for r in counted
            if r["rank"] == rank
        ]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=42, color=colour, marker=marker, edgecolor="white",
                   linewidth=0.5, label=f"{onset} (aa* {aa} nT, rank {rank})", zorder=3)  # fmt: skip
        old = [(s["lon"], s["lat"]) for s in rethly if str(s["storm"]) == onset and s["lat"] is not None]
        ax.scatter([p[0] for p in old], [p[1] for p in old], s=30, marker=marker, facecolor="none", edgecolor=colour,
                   linewidth=1.0, zorder=2)  # fmt: skip
        for lon, lat, name in pts:
            if name in labelled:
                continue
            labelled.add(name)
            offset, align = NUDGE.get(name, ((4, 4), "left"))
            ax.annotate(name, (lon, lat), xytext=offset, textcoords="offset points", fontsize=8, ha=align,
                        color="#222222")  # fmt: skip
    ax.scatter(*BUDAPEST, s=10, marker="s", color="#555555", zorder=4)
    ax.annotate("Budapest", BUDAPEST, xytext=NUDGE["Budapest"][0], textcoords="offset points", fontsize=8,
                style="italic", color="#555555")  # fmt: skip
    km_per_deg_lon = KM_PER_DEG_LAT * math.cos(math.radians(46.2))
    x0, y0 = 24.6, 44.9
    ax.plot([x0, x0 + 100 / km_per_deg_lon], [y0, y0], color="#222222", lw=2)
    ax.annotate("100 km at 46.2° N", (x0 + 50 / km_per_deg_lon, y0), xytext=(0, 4), textcoords="offset points",
                fontsize=8, ha="center")  # fmt: skip
    ax.annotate("N", xy=(26.4, 49.5), xytext=(26.4, 49.05), ha="center", fontsize=9, fontweight="bold",
                arrowprops={"arrowstyle": "-|>", "color": "#222222"})  # fmt: skip
    ax.set_xlim(16.0, 27.0)
    ax.set_ylim(44.3, 49.8)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect(1 / math.cos(math.radians(47)))  # distances read true at the Kingdom's centre
    ax.grid(color="#e4e4e4", lw=0.5)
    ax.tick_params(labelsize=9)
    title = "Storm onset, aa* maximum and rank (legend in rank order); hollow: Réthly and Berkes's places"
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, frameon=False, title=title,
              title_fontsize=8)  # fmt: skip
    fig.savefig(OUT / "fig1_sites.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig1_sites.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
