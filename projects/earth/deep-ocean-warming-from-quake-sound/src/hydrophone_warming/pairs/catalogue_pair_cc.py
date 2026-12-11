"""Catalogue repeater candidates on one source-receiver path: P CC at reference stations, T CC and delay at hydrophone.
Waveforms cache as MiniSEED in OUTDIR/wf/; results go to OUTDIR/<name>_pairs[_MODE].csv. Method follows Wu et al.
2020/2023: P 1-3 Hz, window tP-3 s, 50 s; T bandpassed, CC threshold P>=0.9, T>=0.6.
Arguments: CONFIG_NAME OUTDIR [NPAIRS] [ponly|tconf]   (tconf runs T only for P-confirmed pairs)"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, locations2degrees
from obspy.taup import TauPyModel
from probe_common import containers
from probe_common.seismic import xcorr

CONFIGS: dict[str, dict] = {
    # known path: Sumatra (Nias region) to Diego Garcia H08S hydrophones, as Wu et al. 2023
    "nias_h08": dict(
        box=(-1.0, 3.5, 95.0, 99.0),
        mmin=4.8,
        hyd=[("IRIS", "IM", "H08S1", "EDH")],
        refs=[("GEOFON", "GE", "GSI", "BHZ"), ("IRIS", "II", "WRAB", "BHZ"), ("IRIS", "IU", "CHTO", "BHZ")],
    ),
    # untried path: South Sandwich trench to Ascension H10 (north and south triplets)
    "ssand_h10": dict(
        box=(-62.0, -54.0, -32.0, -22.0),
        mmin=5.3,
        hyd=[("IRIS", "IM", "H10N1", "EDH"), ("IRIS", "IM", "H10S1", "EDH")],
        refs=[
            ("IRIS", "IU", "QSPA", "BHZ"),
            ("IRIS", "II", "SUR", "BHZ"),
            ("IRIS", "IU", "TSUM", "BHZ"),
            ("IRIS", "II", "EFI", "BHZ"),
        ],
    ),
    # untried island-station path: Tonga trench to Rarotonga (IU.RAR) and Tahiti (G.PPTF)
    "tonga_rar": dict(
        box=(-24.0, -15.0, -176.5, -172.0),
        mmin=5.0,
        hyd=[("IRIS", "IU", "RAR", "BHZ"), ("RESIF", "G", "PPTF", "BHZ")],
        refs=[("IRIS", "IU", "CTAO", "BHZ"), ("IRIS", "IU", "SNZO", "BHZ"), ("IRIS", "II", "MSVF", "BHZ")],
    ),
    # untried island-station path: Lesser Antilles and Puerto Rico trench to Bermuda (IU.BBSR)
    "antilles_bbsr": dict(
        box=(13.0, 20.0, -66.0, -59.0),
        mmin=4.5,
        hyd=[("IRIS", "IU", "BBSR", "BHZ")],
        refs=[("IRIS", "IU", "SJG", "BHZ"), ("IRIS", "CU", "ANWB", "BHZ"), ("IRIS", "CU", "GRGR", "BHZ")],
    ),
    # lowered-magnitude catalogue versions of the two hydrophone paths
    "nias_m40": dict(
        box=(-1.0, 3.5, 95.0, 99.0),
        mmin=4.0,
        hyd=[("IRIS", "IM", "H08S1", "EDH")],
        refs=[("GEOFON", "GE", "GSI", "BHZ"), ("IRIS", "II", "WRAB", "BHZ"), ("IRIS", "IU", "CHTO", "BHZ")],
    ),
    "ssand_m45": dict(
        box=(-62.0, -54.0, -32.0, -22.0),
        mmin=4.5,
        hyd=[("IRIS", "IM", "H10N1", "EDH"), ("IRIS", "IM", "H10S1", "EDH")],
        refs=[
            ("IRIS", "IU", "QSPA", "BHZ"),
            ("IRIS", "II", "SUR", "BHZ"),
            ("IRIS", "IU", "TSUM", "BHZ"),
            ("IRIS", "II", "EFI", "BHZ"),
        ],
    ),
    # second-path survey: unmeasured source regions at the open IMS hydrophones H01 (Cape Leeuwin) and H11 (Wake)
    "java_h01": dict(
        box=(-11.0, -7.0, 105.0, 115.0),
        mmin=4.0,
        hyd=[("IRIS", "IM", "H01W1", "EDH"), ("IRIS", "IM", "H01W2", "EDH")],
        refs=[("GEOFON", "GE", "JAGI", "BHZ"), ("GEOFON", "GE", "BBJI", "BHZ")],
    ),
    "mariana_h11": dict(
        box=(12.0, 22.0, 143.0, 148.0),
        mmin=4.0,
        hyd=[("IRIS", "IM", "H11N1", "EDH"), ("IRIS", "IM", "H11S1", "EDH")],
        refs=[("IRIS", "IU", "GUMO", "BHZ"), ("IRIS", "IU", "MAJO", "BHZ")],
    ),
    "izubonin_h11": dict(
        box=(26.0, 33.0, 138.0, 143.0),
        mmin=4.0,
        hyd=[("IRIS", "IM", "H11N1", "EDH"), ("IRIS", "IM", "H11S1", "EDH")],
        refs=[("IRIS", "IU", "MAJO", "BHZ"), ("RESIF", "G", "INU", "BHZ"), ("IRIS", "IU", "GUMO", "BHZ")],
    ),
    "tonga_h11": dict(
        box=(-24.0, -15.0, -176.5, -172.0),
        mmin=4.0,
        hyd=[("IRIS", "IM", "H11S1", "EDH"), ("IRIS", "IM", "H11N1", "EDH")],
        refs=[("IRIS", "IU", "CTAO", "BHZ"), ("IRIS", "IU", "SNZO", "BHZ"), ("IRIS", "II", "MSVF", "BHZ")],
    ),
}
NPAIRS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
MODE = sys.argv[4] if len(sys.argv) > 4 else ""
PONLY = MODE == "ponly"
TBANDS = [(1.5, 2.5), (2.0, 4.0), (3.0, 6.0)]
model = TauPyModel("iasp91")
clients: dict = {}


def client(dc):
    """Return the cached FDSN client for a data centre."""
    if dc not in clients:
        clients[dc] = Client(dc)
    return clients[dc]


def catalogue(cfg, out):
    """Return the path's ComCat catalogue, fetched once into OUTDIR."""
    f = out / f"comcat_{name}.csv"
    if not f.exists():
        la0, la1, lo0, lo1 = cfg["box"]
        url = (
            f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2015-01-01&endtime=2026-01-01"
            f"&minlatitude={la0}&maxlatitude={la1}&minlongitude={lo0}&maxlongitude={lo1}&minmagnitude={cfg['mmin']}"
            f"&maxdepth=60&orderby=time-asc"
        )
        pd.read_csv(url).to_csv(f, index=False)
    df = pd.read_csv(f)
    df = df[df["type"] == "earthquake"].reset_index(drop=True)
    return df


def candidate_pairs(df):
    """Return event pairs within 10 km and 0.3 magnitude units, at least 30 days apart."""
    la, lo, m = np.radians(df.latitude.values), np.radians(df.longitude.values), df.mag.values
    a = np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    d = 2 * 6371 * np.arcsin(np.sqrt(a))
    t = pd.to_datetime(df.time).values
    dt = np.abs((t[:, None] - t) / np.timedelta64(1, "D"))
    i, j = np.triu_indices(len(df), 1)
    ok = (d[i, j] <= 10) & (np.abs(m[i] - m[j]) <= 0.3) & (dt[i, j] >= 30)
    p = pd.DataFrame(dict(i=i[ok], j=j[ok], dkm=d[i, j][ok], dt_days=dt[i, j][ok]))
    print(
        f"{name}: {len(df)} events M>={CONFIGS[name]['mmin']} 2015-2025; {len(p)} catalogue pairs (<=10 km, |dM|<=0.3, dt>=30 d)"
    )
    return p.sort_values("dkm").head(NPAIRS).reset_index(drop=True)


def fetch(dc, *, net, sta, cha, t0, t1, tag):
    """Return one cached waveform window, fetching it on a miss; None when the centre has no data."""
    f = wf / f"{net}.{sta}.{cha}.{tag}.mseed"
    if f.exists():
        return read(str(f)) if f.stat().st_size else None
    if f.name in held:
        data = held.read(f.name)
        return read(io.BytesIO(data)) if data else None
    try:
        st = client(dc).get_waveforms(net, sta, "*", cha, t0, t1)
        st.merge(fill_value=0)
        st = st.select(location=st[0].stats.location)
        st.write(str(f), format="MSEED")
        return st
    except Exception as e:
        print(f"    no data {net}.{sta}.{cha} {tag}: {type(e).__name__}")
        f.touch()
        return None


def coords(dc, *, net, sta, t):
    """Return a station's latitude and longitude, cached; None when the centre does not know it."""
    key = (net, sta)
    if key not in coord_cache:
        try:
            s = client(dc).get_stations(network=net, station=sta, starttime=t, endtime=t + 1)[0][0]
            coord_cache[key] = (s.latitude, s.longitude)
        except Exception:
            coord_cache[key] = None
    return coord_cache[key]


def p_cc(ev1, *, ev2, ref):
    """Return the P-wave correlation and lag of two events at one reference station."""
    dc, net, sta, cha = ref
    t1, t2 = UTCDateTime(ev1.time), UTCDateTime(ev2.time)
    c = coords(dc, net=net, sta=sta, t=t1)
    if c is None:
        return None
    deg = locations2degrees(ev1.latitude, ev1.longitude, *c)
    arr = model.get_travel_times(
        source_depth_in_km=max(ev1.depth, 1), distance_in_degree=deg, phase_list=["P", "p", "Pn"]
    )
    if not arr:
        return None
    tp = arr[0].time
    trs = []
    for _tag, t in (("a", t1), ("b", t2)):
        st = fetch(dc, net=net, sta=sta, cha=cha, t0=t + tp - 60, t1=t + tp + 120, tag=f"{t.strftime('%Y%m%dT%H%M%S')}")
        if st is None:
            return None
        tr = st[0].copy()
        tr.detrend("demean")
        tr.taper(0.05)
        tr.filter("bandpass", freqmin=1, freqmax=3, corners=4, zerophase=True)
        trs.append((tr, t))
    sr = trs[0][0].stats.sampling_rate
    if trs[1][0].stats.sampling_rate != sr:
        return None
    w = []
    for tr, t in trs:
        x = tr.slice(t + tp - 3, t + tp + 47).data.astype(float)
        w.append(x[: int(50 * sr)])
    if min(len(x) for x in w) < int(49 * sr):
        return None
    n = min(len(x) for x in w)
    cc, lag = xcorr(w[0][:n], w[1][:n], int(5 * sr))
    return cc, lag / sr, deg


def t_cc(ev1, ev2, hyd, dp):
    """Return the T-wave correlation and delay of two events at one hydrophone, given the P lag."""
    dc, net, sta, cha = hyd
    t1, t2 = UTCDateTime(ev1.time), UTCDateTime(ev2.time)
    c = coords(dc, net=net, sta=sta, t=t1)
    if c is None:
        return None
    dkm = gps2dist_azimuth(ev1.latitude, ev1.longitude, *c)[0] / 1000
    tt = dkm / 1.51
    out = {}
    trs = []
    for t in (t1, t2):
        st = fetch(dc, net=net, sta=sta, cha=cha, t0=t + tt - 400, t1=t + tt + 500, tag=t.strftime("%Y%m%dT%H%M%S"))
        if st is None:
            return None
        trs.append((st[0], t))
    for band in TBANDS:
        w, snr = [], []
        for tr, t in trs:
            f = tr.copy()
            f.detrend("demean")
            f.taper(0.02)
            f.filter("bandpass", freqmin=band[0], freqmax=band[1], corners=4, zerophase=True)
            sig = f.slice(t + tt - 20, t + tt + 180).data.astype(float)
            noi = f.slice(t + tt - 350, t + tt - 50).data.astype(float)
            snr.append(np.sqrt(np.mean(sig**2)) / (np.sqrt(np.mean(noi**2)) + 1e-30))
            w.append(sig)
        sr = trs[0][0].stats.sampling_rate
        n = min(len(x) for x in w)
        cc, lag = xcorr(w[0][:n], w[1][:n], int(10 * sr))
        # T delay of event 2 relative to event 1, corrected for origin-time error from the P lag
        dtt = lag / sr - (dp if dp is not None else 0.0)
        out[band] = (cc, lag / sr, dtt, min(snr))
    return out, dkm


name, outdir = sys.argv[1], Path(sys.argv[2])
cfg = CONFIGS[name]
wf = outdir / "wf"
wf.mkdir(parents=True, exist_ok=True)
# An empty member marks a request the data centre answered with nothing.
held = containers.Store(wf)
coord_cache: dict = {}
df = catalogue(cfg, outdir)
pairs = candidate_pairs(df)
rows = []
for _, p in pairs.iterrows():
    e1, e2 = df.loc[p.i], df.loc[p.j]
    print(f"pair {e1.time[:19]} M{e1.mag} / {e2.time[:19]} M{e2.mag}: {p.dkm:.1f} km, {p.dt_days:.0f} d")
    pres = []
    for ref in cfg["refs"]:
        r = p_cc(e1, ev2=e2, ref=ref)
        if r:
            print(f"    P {ref[2]} ({r[2]:.0f} deg): CC {r[0]:.2f}, lag {r[1]:+.3f} s")
            pres.append((ref[2], *r))
    best = max(pres, key=lambda x: x[1]) if pres else None
    dp = best[2] if best and best[1] >= 0.9 else None
    if PONLY:
        rows.append(
            dict(
                t1=e1.time,
                m1=e1.mag,
                t2=e2.time,
                m2=e2.mag,
                dkm_src=p.dkm,
                dt_days=p.dt_days,
                best_pref=best[0] if best else None,
                best_pcc=best[1] if best else None,
                p_lag=best[2] if best else None,
                n_ref=len(pres),
            )
        )
        continue
    if MODE == "tconf" and dp is None:
        continue
    for hyd in cfg["hyd"]:
        r = t_cc(e1, e2, hyd, dp)
        if not r:
            continue
        res, dkm = r
        for band, (cc, lag, dtt, snr) in res.items():
            print(
                f"    T {hyd[2]} {dkm:.0f} km {band[0]}-{band[1]} Hz: min SNR {snr:.1f}, CC {cc:.2f}, raw lag {lag:+.3f} s,"
                f" P-corrected {dtt:+.3f} s" + ("" if dp is not None else " (no P CC>=0.9, uncorrected)")
            )
            rows.append(
                dict(
                    t1=e1.time,
                    m1=e1.mag,
                    t2=e2.time,
                    m2=e2.mag,
                    dkm_src=p.dkm,
                    dt_days=p.dt_days,
                    best_pref=best[0] if best else None,
                    best_pcc=best[1] if best else None,
                    p_lag=best[2] if best else None,
                    hyd=hyd[2],
                    dist_km=dkm,
                    band=f"{band[0]}-{band[1]}",
                    t_snr=snr,
                    t_cc=cc,
                    t_lag=lag,
                    t_delay_corr=dtt,
                )
            )
out_csv = outdir / f"{name}_pairs{'_' + MODE if MODE else ''}.csv"
pd.DataFrame(rows).to_csv(out_csv, index=False)
print("wrote", out_csv)
