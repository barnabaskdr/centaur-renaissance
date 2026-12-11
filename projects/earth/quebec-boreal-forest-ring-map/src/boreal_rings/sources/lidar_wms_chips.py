"""Fetch Quebec lidar WMS chips, canopy height unless MHC_LAYER names another layer of the same service
(lidar_ombre, lidar_mnt, lidar_twi, lidar_pentes): lidar_wms_chips.py OUTDIR HALF_KM PX name,lat,lon ..."""

import math
import os
import sys
import time
import urllib.request

out, half, px = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
layer = os.environ.get("MHC_LAYER", "lidar_mhc")
for arg in sys.argv[4:]:
    name, lat, lon = arg.split(",")
    lat, lon = float(lat), float(lon)
    dl = half / 111.2
    dx = half / (111.2 * math.cos(math.radians(lat)))
    u = (
        "https://geoegl.msp.gouv.qc.ca/ws/mffpecofor.fcgi?service=WMS&version=1.3.0&request=GetMap&format=image/png"
        f"&layers={layer}&styles=&crs=EPSG:4326&bbox={lat - dl},{lon - dx},{lat + dl},{lon + dx}&width={px}&height={px}"
    )
    d = urllib.request.urlopen(u, timeout=180).read()
    if not d[:8] == b"\x89PNG\r\n\x1a\n":
        raise ValueError("failed check: d[:8] == b'\\x89PNG\\r\\n\\x1a\\n'")
    open(f"{out}/{name}.png", "wb").write(d)
    print(name, len(d))
    time.sleep(1)
