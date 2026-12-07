"""Write every OSM building's centroid, in EPSG:3035 metres, for one country's Geofabrik extract in data/.
Arguments: england|netherlands|hungary"""

import sys
from pathlib import Path

import numpy as np
import osmium
import osmium.filter
import osmium.osm

from heritage_subsidence.hungary_cells import laea

DATA = Path("data")


def main(country: str) -> None:
    """Write one country's OSM building centroids."""
    lat, lon = [], []
    fp = (
        osmium.FileProcessor(str(DATA / f"{country}-latest.osm.pbf"))
        .with_locations()
        .with_filter(osmium.filter.KeyFilter("building"))
    )
    for obj in fp:
        if not isinstance(obj, osmium.osm.Way):
            continue
        pts = [(n.lat, n.lon) for n in obj.nodes if n.location.valid()]
        if pts:
            a = np.array(pts)
            lat.append(a[:, 0].mean())
            lon.append(a[:, 1].mean())
    x, y = laea(np.array(lat), lon=np.array(lon))
    np.save(DATA / f"{country}_buildings.npy", np.stack([x, y]).astype(np.float32))
    print(f"{country}: {len(x)} buildings")


if __name__ == "__main__":
    main(country=sys.argv[1])
