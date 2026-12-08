"""Frozen Europe matched control: do listed sites sink locally more often than density-matched unlisted buildings?
`fetch CC` streams one country's Geofabrik extracts into dl/osm/<cc>_buildings.npy (building way centroids,
EPSG:3035), resuming per extract; `test` runs the frozen comparison on every country in COUNTRIES, writing
out/matched_control.txt and out/matched_control_countries.csv. Run from the probe folder."""

import sys
from array import array
from pathlib import Path

import numpy as np
import osmium
import osmium.filter
import osmium.osm
import pandas as pd
from requests import get
from scipy.spatial import KDTree

from heritage_subsidence.europe.relative_ranking import OUTER_M, TILE_M, _blocks, _grid
from heritage_subsidence.hungary_cells import CELL_M, laea
from heritage_subsidence.hungary_relative_ranking import SEED, relative

DL = Path("dl/osm")
OUT = Path("out")
GEOFABRIK = "https://download.geofabrik.de/europe/"
# every country with at least 1,000 Wikidata sites carrying a relative velocity in out/relative_eu.csv
COUNTRIES = {"at": "austria", "be": "belgium", "cz": "czech-republic", "de": "germany", "dk": "denmark",
             "ee": "estonia", "es": "spain", "fi": "finland", "fr": "france", "gb": "united-kingdom",
             "gr": "greece", "it": "italy", "lv": "latvia", "no": "norway", "pl": "poland", "pt": "portugal",
             "ro": "romania", "se": "sweden", "si": "slovenia", "sk": "slovakia"}  # fmt: skip
# the two largest extracts are fetched by region to keep each step under half an hour (overseas France left out)
_FR = ("alsace aquitaine auvergne basse-normandie bourgogne bretagne centre champagne-ardenne corse franche-comte "
       "haute-normandie ile-de-france languedoc-roussillon limousin lorraine midi-pyrenees nord-pas-de-calais "
       "pays-de-la-loire picardie poitou-charentes provence-alpes-cote-d-azur rhone-alpes")  # fmt: skip
_DE = ("baden-wuerttemberg bayern berlin brandenburg bremen hamburg hessen mecklenburg-vorpommern niedersachsen "
       "nordrhein-westfalen rheinland-pfalz saarland sachsen sachsen-anhalt schleswig-holstein thueringen")  # fmt: skip
PARTS = {"de": [f"germany/{r}" for r in _DE.split()], "fr": [f"france/{r}" for r in _FR.split()]}
NEAR_M = 30.0  # a site counts as a building within this distance of an OSM building centroid; unlisted lie beyond it
UNLISTED_N, DENSITY_R, DECILES, BOOT, CHUNK = (
    100_000,
    5,
    10,
    2000,
    200_000,
)  # density: buildings in the 11 x 11 cells around a cell


def fetch(cc: str) -> None:
    """Download one country's extracts, write its building centroids and delete the extracts."""
    DL.mkdir(parents=True, exist_ok=True)
    parts = []
    for part in PARTS.get(cc, [COUNTRIES[cc]]):
        done = DL / f"{part.replace('/', '_')}_centroids.npy"
        if not done.exists():
            _part(part=part, done=done)
        parts.append(np.load(done))
    # a way crossing a region border sits in both regions' extracts with the same centroid
    ll = np.unique(np.concatenate(parts), axis=0)
    x, y = laea(ll[:, 0], lon=ll[:, 1])
    np.save(DL / f"{cc}_buildings.npy", np.stack([x, y]).astype(np.float32))
    for part in PARTS.get(cc, [COUNTRIES[cc]]):
        (DL / f"{part.replace('/', '_')}_centroids.npy").unlink()
    print(f"🏠 {cc}: {len(x)} buildings")


def _part(*, part: str, done: Path) -> None:
    pbf = DL / f"{part.replace('/', '_')}-latest.osm.pbf"
    with get(f"{GEOFABRIK}{part}-latest.osm.pbf", stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(pbf, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 22):
                f.write(chunk)
    # float64 arrays, not lists of Python floats: lists for a large country's ways pass the memory guard's limit
    lat, lon = array("d"), array("d")
    # node locations in a file-backed index: the in-memory default took 5.5x the extract (1.75 GB for Slovenia)
    idx = pbf.with_suffix(".nodes")
    fp = (
        osmium.FileProcessor(str(pbf))
        .with_locations(f"sparse_file_array,{idx}")
        .with_filter(osmium.filter.KeyFilter("building"))
    )
    for obj in fp:
        if isinstance(obj, osmium.osm.Way):
            pts = [(n.lat, n.lon) for n in obj.nodes if n.location.valid()]
            if pts:
                a = np.array(pts)
                lat.append(a[:, 0].mean())
                lon.append(a[:, 1].mean())
    # saved per part so a killed country resumes at its next region rather than from the start
    np.save(done, np.c_[np.frombuffer(lat), np.frombuffer(lon)])
    pbf.unlink()
    idx.unlink()
    print(f"🧱 {part}: {len(lat)} ways", flush=True)


def _country(cc: str, *, sites: pd.DataFrame, allpts: pd.DataFrame) -> dict:
    bx, by = np.load(DL / f"{cc}_buildings.npy").astype(float)
    btree = KDTree(np.c_[bx, by])
    ptree = KDTree(allpts[["x", "y"]].to_numpy())
    near, _ = btree.query(sites[["x", "y"]].to_numpy(), distance_upper_bound=NEAR_M)
    listed = sites[np.isfinite(near)]
    tiles = {(int(e), int(n)) for dx in (-OUTER_M, 0, OUTER_M) for dy in (-OUTER_M, 0, OUTER_M)
             for e, n in zip((sites["x"] + dx) // TILE_M, (sites["y"] + dy) // TILE_M, strict=True)}  # fmt: skip
    rng = np.random.default_rng(SEED)
    btile = (bx // TILE_M).astype(int) * 1000 + (by // TILE_M).astype(int)
    lt = ((listed["x"] // TILE_M).astype(int) * 1000 + (listed["y"] // TILE_M).astype(int)).to_numpy()
    l_dens, l_cell, u_rel, u_dens = [], [], [], []
    blocks = _blocks(tiles)
    share, lst_parts = [], []
    for block in blocks:
        g = _grid(block)
        if g is None:
            share.append(None)
            continue
        grid, x0, y1 = g
        codes = [e * 1000 + n for e, n in block]
        inb = np.isin(btile, codes)
        r, c = ((y1 - (by[inb] // CELL_M * CELL_M + CELL_M // 2)) // CELL_M).astype(int), (
            (bx[inb] // CELL_M * CELL_M + CELL_M // 2 - x0) // CELL_M).astype(int)  # fmt: skip
        ok = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
        count = np.zeros(grid.shape)
        np.add.at(count, (r[ok], c[ok]), 1)
        win = 2 * DENSITY_R + 1
        cs = np.pad(count, ((DENSITY_R + 1, DENSITY_R), (DENSITY_R + 1, DENSITY_R))).cumsum(0).cumsum(1)
        dens = cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]
        lin = np.isin(lt, codes)
        lr = ((y1 - (listed["y"][lin] // CELL_M * CELL_M + CELL_M // 2)) // CELL_M).to_numpy(dtype=int)
        lc = ((listed["x"][lin] // CELL_M * CELL_M + CELL_M // 2 - x0) // CELL_M).to_numpy(dtype=int)
        l_dens.append(dens[lr, lc])
        l_cell.append(lr * 1_000_000 + lc + len(share) * 10**12)
        lst_parts.append(listed[lin])
        share.append((np.nonzero(inb)[0][ok], r[ok], c[ok], grid, dens))
    lst = pd.concat(lst_parts)
    l_dens, l_cell = np.concatenate(l_dens), np.concatenate(l_cell)
    # unlisted: buildings in a block grid, beyond NEAR_M of every Wikidata point, with a relative velocity
    pool_b = np.concatenate([np.full(len(s[0]), b) for b, s in enumerate(share) if s is not None])
    pool_k = np.concatenate([np.arange(len(s[0])) for s in share if s is not None])
    order = rng.permutation(len(pool_b))
    for start in range(0, len(order), CHUNK):
        sel = order[start : start + CHUNK]
        pb, pk = pool_b[sel], pool_k[sel]
        far = np.full(len(sel), False)
        rel = np.full(len(sel), np.nan)
        dn = np.zeros(len(sel))
        for b in np.unique(pb):
            m = pb == b
            ids, r, c, grid, dens = share[b]
            k = pk[m]
            far[m] = np.isinf(ptree.query(np.c_[bx[ids[k]], by[ids[k]]], distance_upper_bound=NEAR_M)[0])
            rel[m] = relative(grid=grid, rows=r[k], cols=c[k])
            dn[m] = dens[r[k], c[k]]
        keep = far & np.isfinite(rel)
        u_rel.extend(rel[keep][: UNLISTED_N - len(u_rel)])
        u_dens.extend(dn[keep][: UNLISTED_N - len(u_dens)])
        if len(u_rel) == UNLISTED_N:
            break
    u_rel, u_dens = np.array(u_rel), np.array(u_dens)
    return {"listed": lst, "l_dens": l_dens, "l_cell": l_cell, "u_rel": u_rel, "u_dens": u_dens,
            "sites": len(sites), "buildings": len(bx)}  # fmt: skip


def _rate(*, l_dens: np.ndarray, u_dens: np.ndarray, u_flag: np.ndarray) -> float:
    edges = np.unique(np.percentile(l_dens, np.linspace(0, 100, DECILES + 1)))
    lb = np.digitize(l_dens, edges[1:-1])
    ub = np.clip(np.digitize(u_dens, edges[1:-1]), 0, len(edges) - 2)
    return float(sum((lb == b).mean() * u_flag[ub == b].mean() for b in range(len(edges) - 1) if (ub == b).any()))


def test() -> None:
    """Run the frozen comparison on every country and print the pooled verdict."""
    pts = pd.read_csv("out/europe_monuments_relative.csv", keep_default_na=False, na_values=[""],
                      dtype={"label": str, "designations": str})  # fmt: skip
    pts["x"], pts["y"] = laea(pts["lat"].to_numpy(), lon=pts["lon"].to_numpy())
    rows, boot_o, boot_e = [], np.zeros(BOOT), np.zeros(BOOT)
    for cc in COUNTRIES:
        allpts = pts[pts["country"] == cc]
        d = _country(cc, sites=allpts[allpts["rel"].notna()].reset_index(drop=True), allpts=allpts)
        lst, line = d["listed"], float(allpts["line"].iloc[0])
        lflag, uflag = (lst["rel"] < line).to_numpy(), d["u_rel"] < line
        rate = _rate(l_dens=d["l_dens"], u_dens=d["u_dens"], u_flag=uflag)
        o, e = int(lflag.sum()), len(lst) * rate
        rng = np.random.default_rng(SEED)
        cells, inv = np.unique(d["l_cell"], return_inverse=True)
        for b in range(BOOT):
            times = np.bincount(rng.integers(0, len(cells), len(cells)), minlength=len(cells))[inv]
            idx = np.repeat(np.arange(len(inv)), times)
            j = rng.integers(0, len(uflag), len(uflag))
            boot_o[b] += lflag[idx].sum() * len(lst) / len(idx)
            boot_e[b] += len(lst) * _rate(l_dens=d["l_dens"][idx], u_dens=d["u_dens"][j], u_flag=uflag[j])
        rows.append({"country": cc, "sites_with_rel": d["sites"], "buildings": d["buildings"], "listed": len(lst),
                     "listed_flagged": o, "listed_rate": o / len(lst), "unlisted": len(uflag),
                     "unlisted_flagged": int(uflag.sum()), "unlisted_rate_matched": rate,
                     "ratio": o / e if e else np.nan, "line": line})  # fmt: skip
        print(f"🏛️ {rows[-1]}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "matched_control_countries.csv", index=False, float_format="%.5g")
    o, e = t["listed_flagged"].sum(), (t["listed"] * t["unlisted_rate_matched"]).sum()
    lo, hi = np.percentile(boot_o / boot_e, [2.5, 97.5])
    verdict = "LISTED SINK MORE" if lo > 1 else "LISTED SINK LESS" if hi < 1 else "PARITY NOT EXCLUDED"
    text = (f"countries {len(t)}; listed sites near a building {t['listed'].sum()}, flagged {o}; expected from "
            f"density-matched unlisted buildings {e:.1f}\npooled ratio {o / e:.3f}, 95% interval {lo:.3f} to {hi:.3f} "
            f"(listed resampled by 100 m cell, unlisted by building, within country)\n"
            f"verdict: {verdict}\n")  # fmt: skip
    (OUT / "matched_control.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    fetch(sys.argv[2]) if sys.argv[1] == "fetch" else test()
