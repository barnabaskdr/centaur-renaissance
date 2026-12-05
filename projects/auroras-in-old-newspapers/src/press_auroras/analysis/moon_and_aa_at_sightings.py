"""Moon phase and altitude, and the highest homogenised aa (aa_H) in the 3-hour bin holding the reported hour or the two
before it, at each counted site at that hour (21:30 where none); positions from astropy's ephemeris.
Clock: local mean time before Hungary's railways took Central European Time on 1 October 1891, CET after."""

import math
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import astropy.units as u
import yaml
from astropy.coordinates import AltAz, EarthLocation, get_body, get_sun
from astropy.time import Time
from astropy.utils import iers

iers.conf.auto_download = False  # the bundled table covers 1873-1918 polar motion well enough for a degree
CET_FROM = date(1891, 10, 1)
QUIET_NT = 60  # the aa* list's storm threshold, applied here to single 3-hour bins
HOUR = re.compile(r"(\d{1,2})(?::(\d\d))?(?:-\d{1,2})?\s*(am|pm)")


def main() -> None:
    """Print moon phase and altitude, sun altitude and aa_H at each counted sighting."""
    rows = [r for r in yaml.safe_load(Path("data/sightings.yaml").read_text(encoding="utf-8")) if r["counted"]]
    places = yaml.safe_load(Path("data/places.yaml").read_text(encoding="utf-8"))
    aah = {}
    for line in Path("dl/data/deep/aah_3h.txt").read_text(encoding="utf-8").splitlines():
        f = line.split()
        if f and f[0].isdigit():  # bins are labelled by their mid-hour (1.5, 4.5, ...)
            aah[datetime(int(f[0]), int(f[1]), int(f[2]), int(float(f[3]) - 1.5))] = float(f[5])
    print("storm      site               local time        clock  moon lit  moon alt  sun alt  aa_H max")
    for r in rows:
        p = places[r["place"]]
        night = date.fromisoformat(str(r["night"]))
        m = HOUR.search(r["time"] or "")
        hh, mm = (int(m[1]) % 12 + (12 if m[3] == "pm" else 0), int(m[2] or 0)) if m else (21, 30)
        day = night + timedelta(days=1) if m and m[3] == "am" else night
        local = datetime(day.year, day.month, day.day, hh, mm)
        offset_h = 1.0 if night >= CET_FROM else p["lon"] / 15  # CET, or local mean time
        t = Time(local - timedelta(hours=offset_h), scale="utc")
        frame = AltAz(obstime=t, location=EarthLocation(lat=p["lat"] * u.deg, lon=p["lon"] * u.deg))
        moon, sun = get_body("moon", t), get_sun(t)
        ut = local - timedelta(hours=offset_h)
        start = datetime(ut.year, ut.month, ut.day, ut.hour - ut.hour % 3)
        aa = max(aah[start - timedelta(hours=3 * k)] for k in range(3))
        lit = (1 - math.cos(sun.separation(moon).rad)) / 2
        clock = "CET" if night >= CET_FROM else "LMT"
        moon_alt, sun_alt = moon.transform_to(frame).alt.deg, sun.transform_to(frame).alt.deg
        print(
            f"{r['storm']} {r['place']:18s} {local:%Y-%m-%d %H:%M} {clock:5s}  {lit * 100:6.0f}%  {moon_alt:7.0f}°  "
            f"{sun_alt:6.0f}°"
            f"  {aa:6.0f} nT{'  quiet' if aa < QUIET_NT else ''}"
        )


if __name__ == "__main__":
    main()
