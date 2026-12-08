"""Vertical TEC over one GNSS station, every 5 minutes, from GPS P1/P2 codes levelled to L1/L2 phase per arc,
corrected with CODE's satellite and station code biases, mapped on a 350 km shell from elevations of at least 30°.
Writes OUT_NPZ with `days` (ISO dates) and `vtec` (days x 288, TECU, NaN where no satellite qualifies).
Arguments: DATA_DIR STATION OUT_NPZ   (DATA_DIR as fetch_igs_station.py writes it, STATION like USUD)"""

import gzip
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import hatanaka
import numpy as np

C = 299792458.0
F1, F2 = 1575.42e6, 1227.60e6
K = 40.3e16 * (1 / F2**2 - 1 / F1**2)  # metres of P2-P1 per TECU
LAM1, LAM2 = C / F1, C / F2
R_E, H_SHELL = 6371.0, 350.0  # km
ELEV_MIN = 30.0
CODES = ("C1W", "C2W", "L1C", "L2W")
GAP_S = 90.0  # an arc breaks at a gap longer than this
SLIP_M = 1.0  # or at a jump in L1-L2 phase this large between 30 s epochs (about 10 TECU)
MIN_ARC = 20  # epochs (10 minutes) needed to level an arc


# RINEX 3 observation records: '> yyyy mm dd hh mm ss flag n' then one line per satellite, 16 columns per value.
def _obs(path: pathlib.Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    lines = hatanaka.decompress(path.read_bytes()).decode("ascii", "replace").splitlines()
    end = next(i for i, ln in enumerate(lines) if "END OF HEADER" in ln)
    types, xyz, i = [], None, 0
    while i < end:
        ln = lines[i]
        if ln[60:].startswith("APPROX POSITION XYZ"):
            xyz = np.array(ln[:42].split(), float) / 1000
        if ln[60:].startswith("SYS / # / OBS TYPES") and ln[0] == "G":
            n, types = int(ln[3:6]), ln[7:60].split()
            while len(types) < n:
                i += 1
                types += lines[i][7:60].split()
        i += 1
    if xyz is None or not types:
        raise SystemExit(f"{path}: no position or GPS observation types")
    col = [types.index(c) for c in CODES]
    rec = {}
    sec = 0.0
    for ln in lines[end + 1 :]:
        if ln.startswith(">"):
            hh, mm, ss = int(ln[13:15]), int(ln[16:18]), float(ln[19:29])
            sec = hh * 3600 + mm * 60 + ss
            continue
        if not ln.startswith("G"):
            continue
        vals = []
        for c in col:
            s = ln[3 + 16 * c : 3 + 16 * c + 14].strip()
            vals.append(float(s) if s else np.nan)
        rec.setdefault(ln[:3], []).append((sec, *vals))
    return xyz, {k: np.array(v) for k, v in rec.items()}


# SP3-c/d: '*  yyyy mm dd hh mm ss' epochs, 'PG01 x y z clk' in km, GPS time.
def _sp3(path: pathlib.Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    t, pos, sec, day0 = [], {}, 0.0, None
    with gzip.open(path, "rt") as fh:
        for ln in fh:
            if ln.startswith("* "):
                f = ln.split()
                day0 = day0 or f[3]
                sec = (
                    (f[3] != day0) * 86400 + int(f[4]) * 3600 + int(f[5]) * 60 + float(f[6])
                )  # last epoch is next 00:00
                t.append(sec)
            elif ln.startswith("PG"):
                pos.setdefault(ln[1:4], []).append((sec, float(ln[4:18]), float(ln[18:32]), float(ln[32:46])))
    return np.array(t), {k: np.array(v) for k, v in pos.items()}


# IONEX auxiliary block: 'G01  bias rms  PRN / BIAS / RMS' and 'G  USUD domes  bias rms  STATION / BIAS / RMS', ns.
def _biases(path: pathlib.Path, *, station: str) -> tuple[dict[str, float], float]:
    sat, sta = {}, None
    with gzip.open(path, "rt") as fh:
        for ln in fh:
            if ln[60:].startswith("PRN / BIAS / RMS") and ln[3] == "G":
                sat[ln[3:6]] = float(ln[6:16])
            elif ln[60:].startswith("STATION / BIAS / RMS") and ln[3] == "G" and ln[6:10] == station:
                sta = float(ln[26:36])
            elif "END OF AUX DATA" in ln:
                break
    if sta is None:
        raise ValueError(f"{path}: no GPS bias for {station}")
    return sat, sta


def _elev(rx: np.ndarray, *, sv: np.ndarray) -> np.ndarray:
    up = rx / np.linalg.norm(rx)
    d = sv - rx
    return np.degrees(np.arcsin((d @ up) / np.linalg.norm(d, axis=1)))


def day_vtec(args: tuple[pathlib.Path, str, str]) -> np.ndarray:
    """Return one day's 288 five-minute vTEC means over satellites, NaN where none qualifies."""
    data, station, day = args
    out = np.full(288, np.nan)
    try:
        rx, obs = _obs(data / f"{day}.crx.gz")
        _, orb = _sp3(data / f"{day}.orb.sp3.gz")
        dcb_sat, dcb_sta = _biases(data / f"{day}.gim.inx.gz", station=station)
    except (OSError, ValueError, EOFError) as e:
        print(f"skip {day}: {e}", file=sys.stderr)
        return out
    sums, counts = np.zeros(288), np.zeros(288)
    for prn, a in obs.items():
        if prn not in orb or prn not in dcb_sat:
            continue
        a = a[np.all(np.isfinite(a[:, 1:]), axis=1)]
        if len(a) < MIN_ARC:
            continue
        t = a[:, 0]
        p4 = a[:, 2] - a[:, 1]
        l4 = LAM1 * a[:, 3] - LAM2 * a[:, 4]
        o = orb[prn]
        sv = np.column_stack([np.interp(t, o[:, 0], o[:, j]) for j in (1, 2, 3)])
        el = _elev(rx, sv=sv)
        brk = np.flatnonzero((np.diff(t) > GAP_S) | (np.abs(np.diff(l4)) > SLIP_M)) + 1
        for seg in np.split(np.arange(len(t)), brk):
            ok = seg[el[seg] >= ELEV_MIN]
            if len(seg) < MIN_ARC or len(ok) == 0:
                continue
            w = np.sin(np.radians(el[seg])) ** 2
            lev = l4[seg] + np.average(p4[seg] - l4[seg], weights=w)  # phase carries code's absolute level
            stec = (lev + C * 1e-9 * (dcb_sat[prn] + dcb_sta)) / K
            z = np.radians(90 - el[seg])
            vtec = stec * np.cos(np.arcsin(R_E / (R_E + H_SHELL) * np.sin(z)))
            sel = el[seg] >= ELEV_MIN
            b = (t[seg][sel] // 300).astype(int)
            np.add.at(sums, b, vtec[sel])
            np.add.at(counts, b, 1)
    with np.errstate(invalid="ignore"):
        return sums / counts


def main() -> None:
    """Compute every day held in DATA_DIR, eight days at a time, and save the series."""
    data, station, out = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
    days = sorted(p.name[:10] for p in data.glob("*.crx.gz"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        vtec = np.array(list(pool.map(day_vtec, [(data, station, d) for d in days], chunksize=4)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, days=np.array(days), vtec=vtec)
    good = np.isfinite(vtec).mean(axis=1)
    print(f"{len(days)} days, {int((good > 0.9).sum())} with over 90% of bins filled, median vTEC "
          f"{np.nanmedian(vtec):.1f} TECU")  # fmt: skip


if __name__ == "__main__":
    main()
