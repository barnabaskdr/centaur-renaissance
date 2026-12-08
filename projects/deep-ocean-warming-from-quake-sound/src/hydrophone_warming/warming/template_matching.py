"""Template matching over the wider Sumatra source region, repeater pairs and H08 T-wave delays, frozen in probe.md.
Stages: catalogue, templates, scan STATION YEAR, merge, pairs, tfetch, tcc, fit, fit_nias, robust (probe folder).
Output under out/tm/: CSVs, per-station-year scan JSONL, and out/tm/wf.sqlite holding every waveform window by key.
Detection follows Wu et al. 2023 (P templates, CC >= 0.6); pairs and delays follow pairs/catalogue_pair_cc.py."""

import io
import json
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from obspy import Stream, UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.geodetics import gps2dist_azimuth, locations2degrees
from obspy.taup import TauPyModel
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

OUT = Path("out/tm")
BOX, MMIN, MAXDEPTH = (-6.0, 6.0, 92.0, 104.0), 4.0, 60  # Nias box widened to the Sumatra margin the GE stations cover
YEARS = range(2015, 2026)
STATIONS = {
    "GSI": (1.3039, 97.5755),
    "LHMI": (5.2288, 96.9472),
    "BKNI": (0.3262, 101.0396),
    "MNAI": (-4.3605, 102.9557),
}
NEAREST, MAX_KM = 2, 600  # each template scans at its two nearest stations, as Wu et al. 2023 used GSI and PSI
FS, BAND = 10.0, (1.0, 3.0)  # detection at 10 Hz in the P band catalogue_pair_cc.py uses
LEAD, TLEN = 3.0, 40.0  # template window: P - 3 s, 40 s
CC_DETECT = 0.6  # Wu et al. 2023's detection line
NFFT = 8192  # overlap-save segment for the matched filter
PFS, PPRE, PPOST = 20.0, 8.0, 52.0  # stored P window per detection at native 20 Hz, wide enough for a 5 s lag search
SAME_S = 5.0  # detections closer in origin time than this are one event
MAX_CAND = 20_000_000  # pair budget: past it, new events need a higher detection CC, raised in 0.05 steps
P_KEEP = 0.8  # pairs_p.csv keeps pairs from this P CC, for the record; only P_CC pairs go on
HYD = ["H08S1", "H08S2", "H08S3"]
TBANDS = [(1.5, 2.5), (2.0, 4.0), (3.0, 6.0)]
FIT_BAND, P_CC, T_CC = "1.5-2.5", 0.9, 0.6
S_PER_K = -5.46  # Wu et al. 2023's H08 sensitivity at 2 Hz for the Nias path, s per K
NIAS_BOX = (-1.0, 3.5, 95.0, 99.0)  # the original Nias box, where catalogue T waves stayed coherent
NIAS = (1.5, 97.0)  # path-length reference: delays are scaled to the Nias-H08 path that S_PER_K describes
WU_MK_YR = 4.4  # Wu et al. 2020 SM Table S1, central path, 2005-2016: 0.044 +- 0.002 K per decade (ECCO 0.039)
YEAR = 365.25
model = TauPyModel("iasp91")
_local = threading.local()


def _db() -> sqlite3.Connection:
    if not hasattr(_local, "db"):
        _local.db = sqlite3.connect(OUT / "wf.sqlite", timeout=120)
        _local.db.execute("pragma journal_mode=wal")
        _local.db.execute("create table if not exists wf (key text primary key, data blob)")
    return _local.db


def _client(dc: str) -> Client:
    if not hasattr(_local, "clients"):
        _local.clients = {}
    if dc not in _local.clients:
        _local.clients[dc] = Client(dc, timeout=120)
    return _local.clients[dc]


def _get(*, dc: str, net: str, sta: str, cha: str, t0: UTCDateTime, t1: UTCDateTime, key: str) -> Stream | None:
    row = _db().execute("select data from wf where key = ?", (key,)).fetchone()
    if row is not None:
        return read(io.BytesIO(row[0])) if row[0] else None
    try:
        st = _client(dc).get_waveforms(net, sta, "*", cha, t0, t1)
        st = st.select(location=st[0].stats.location)
        st.merge(fill_value=0)
        buf = io.BytesIO()
        st.write(buf, format="MSEED")
        data = buf.getvalue()
    except FDSNNoDataException:
        st, data = None, b""
    except Exception as e:
        print(f"    fetch failed {key}: {type(e).__name__}", flush=True)
        return None
    with _db():
        _db().execute("insert or replace into wf values (?, ?)", (key, data))
    return st


def _tp(lat: float, *, lon: float, depth: float, sta: str) -> float:
    deg = locations2degrees(lat, lon, *STATIONS[sta])
    arr = model.get_travel_times(
        source_depth_in_km=max(depth, 1.0), distance_in_degree=deg, phase_list=["P", "p", "Pn"]
    )
    return arr[0].time


def _band(tr, *, fs_out: float) -> np.ndarray:
    tr = tr.copy()
    tr.detrend("demean")
    tr.taper(0.01)
    tr.filter("bandpass", freqmin=BAND[0], freqmax=BAND[1], corners=4, zerophase=True)
    step = round(tr.stats.sampling_rate / fs_out)
    return tr.data[::step].astype(np.float32)


def _nearest(lat: float, *, lon: float) -> list[str]:
    d = {s: gps2dist_azimuth(lat, lon, *c)[0] / 1000 for s, c in STATIONS.items()}
    return [s for s in sorted(d, key=lambda k: d[k]) if d[s] <= MAX_KM][:NEAREST]


def catalogue() -> None:
    """Fetch the ComCat template catalogue for the wider box."""
    la0, la1, lo0, lo1 = BOX
    url = (
        f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2015-01-01&endtime=2026-01-01"
        f"&minlatitude={la0}&maxlatitude={la1}&minlongitude={lo0}&maxlongitude={lo1}&minmagnitude={MMIN}"
        f"&maxdepth={MAXDEPTH}&orderby=time-asc"
    )
    df = pd.read_csv(url)
    df = df[df["type"] == "earthquake"].reset_index(drop=True)
    df.to_csv(OUT / "comcat.csv", index=False)
    print(f"{len(df)} ComCat events M>={MMIN}, depth <= {MAXDEPTH} km, 2015-2025 in {BOX}")


def _template(row: pd.Series, sta: str, tp: float) -> tuple | None:
    t = UTCDateTime(row.time)
    st = _get(dc="GEOFON", net="GE", sta=sta, cha="BHZ", t0=t + tp - 60, t1=t + tp + 120, key=f"tpl/{sta}/{row.id}")
    if st is None:
        return None
    tr = st[0]
    x = _band(tr, fs_out=FS)
    i0 = round((t + tp - LEAD - tr.stats.starttime) * FS)
    w = x[i0 : i0 + int(TLEN * FS)]
    if len(w) < int(TLEN * FS) or not np.isfinite(w).all() or w.std() == 0:
        return None
    return row.id, w, tp - LEAD, float(w.std())


def templates() -> None:
    """Cut each catalogue event's P template at its nearest stations; one npz per station."""
    cat = pd.read_csv(OUT / "comcat.csv")
    jobs = [(r, s) for _, r in cat.iterrows() for s in _nearest(r.latitude, lon=r.longitude)]
    tps = [_tp(r.latitude, lon=r.longitude, depth=r.depth, sta=s) for r, s in jobs]  # TauP is not thread-safe
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda j, tp: (j[1], _template(*j, tp)), jobs, tps))
    for sta in STATIONS:
        got = [r for s, r in res if s == sta and r is not None]
        if got:
            ids, ws, offs, sds = zip(*got, strict=False)
            np.savez(
                OUT / f"templates_{sta}.npz", ids=np.array(ids), w=np.array(ws), off=np.array(offs), sd=np.array(sds)
            )
        print(f"{sta}: {len(got)} templates of {sum(s == sta for _, s in jobs)}")


def _day(sta: str, day: UTCDateTime) -> Stream | None:
    try:
        st = _client("GEOFON").get_waveforms("GE", sta, "*", "BHZ", day - 60, day + 86460)
    except FDSNNoDataException:
        return Stream()
    except Exception as e:
        print(f"    day fetch failed {sta} {day.date}: {type(e).__name__}", flush=True)
        return None
    st = st.select(location=st[0].stats.location)
    st.merge(fill_value=0)
    return st


def scan(sta: str, *, year: int) -> None:
    """Matched-filter one station-year on MPS; store every detection and its native-rate P window."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    z = np.load(OUT / f"templates_{sta}.npz")
    w = z["w"] - z["w"].mean(axis=1, keepdims=True)
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    _n, L = w.shape
    ft = torch.fft.rfft(torch.from_numpy(w.astype(np.float32)).to(dev), n=NFFT).conj()
    log = OUT / f"scan_{sta}_{year}.jsonl"
    done = {json.loads(s)["day"] for s in log.read_text().splitlines()} if log.exists() else set()
    days = [UTCDateTime(year, 1, 1) + 86400 * k for k in range(366)]
    days = [d for d in days if d.year == year and str(d.date) not in done]
    with ThreadPoolExecutor(1) as ex:
        futs = [ex.submit(_day, sta, days[0])] if days else []
        for i, day in enumerate(days):
            st = futs.pop().result()
            if i + 1 < len(days):
                futs.append(ex.submit(_day, sta, days[i + 1]))
            if st is None:
                continue  # transient failure: left out of the log, so a rerun retries it
            dets = _scan_day(st, day=day, ft=ft, L=L, z=z, dev=dev, sta=sta) if len(st) else []
            with open(log, "a") as f:
                f.write(json.dumps({"day": str(day.date), "n": len(dets)}) + "\n")
            print(f"{sta} {day.date}: {len(dets)} detections", flush=True)


def _scan_day(st: Stream, *, day: UTCDateTime, ft: torch.Tensor, L: int, z, dev, sta: str) -> list:
    tr = st[0]
    if tr.stats.sampling_rate != PFS:
        tr.resample(PFS)
    x20 = _band(tr, fs_out=PFS)
    x = x20[:: int(PFS / FS)]
    c1 = np.concatenate([[0.0], np.cumsum(x.astype(np.float64))])
    c2 = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    s1, s2 = c1[L:] - c1[:-L], c2[L:] - c2[:-L]
    var = s2 - s1**2 / L
    good = var > 1e-6 * np.median(var[var > 0]) if (var > 0).any() else np.zeros_like(var, bool)
    norm = torch.from_numpy(np.where(good, np.sqrt(np.maximum(var, 1e-30)), np.inf).astype(np.float32)).to(dev)
    t0 = tr.stats.starttime
    nv, step = len(var), NFFT - L + 1
    nseg = -(-nv // step)
    xp = np.zeros((nseg - 1) * step + NFFT, dtype=np.float32)
    xp[: len(x)] = x
    fx = torch.fft.rfft(torch.from_numpy(xp).to(dev).unfold(0, NFFT, step), n=NFFT)
    hits = []
    for b in range(0, ft.shape[0], 64):
        r = torch.fft.irfft(fx[None] * ft[b : b + 64, None], n=NFFT)[:, :, :step]
        cc = r.reshape(r.shape[0], -1)[:, :nv] / norm
        k, j = torch.nonzero(cc >= CC_DETECT, as_tuple=True)
        hits.append(np.c_[k.cpu().numpy() + b, j.cpu().numpy(), cc[k, j].cpu().numpy()])
    h = np.concatenate(hits) if hits else np.zeros((0, 3))
    h = h[np.lexsort((h[:, 1], h[:, 0]))]
    # one detection per template per run of above-line samples less than 30 s apart: its peak
    new = np.r_[True, (np.diff(h[:, 0]) != 0) | (np.diff(h[:, 1]) > 300)] if len(h) else np.zeros(0, bool)
    grp = np.cumsum(new) - 1
    order = np.lexsort((-h[:, 2], grp))
    peaks = h[order][np.r_[True, np.diff(grp[order]) != 0]] if len(h) else h
    rows = []
    for kk, jj, v in peaks:
        ws = t0 + jj / FS
        if day <= ws < day + 86400:
            rows.append((int(kk), ws, float(v), float(np.sqrt(var[int(jj)] / L)) / float(z["sd"][int(kk)])))
    out = []
    db = _db()
    with db:
        for tid, ws, v, amp in rows:
            key = f"det/{sta}/{ws.strftime('%Y%m%dT%H%M%S.%f')[:-4]}/{z['ids'][tid]}"
            i0 = round((ws + LEAD - PPRE - t0) * PFS)
            seg = x20[max(i0, 0) : i0 + int((PPRE + PPOST) * PFS)]
            if i0 < 0 or len(seg) < int((PPRE + PPOST) * PFS):
                continue
            seg = seg / (np.abs(seg).max() + 1e-30)  # unit peak: counts overflow float16, and CC ignores scale
            db.execute("insert or replace into wf values (?, ?)", (key, seg.astype(np.float16).tobytes()))
            out.append({"tid": str(z["ids"][tid]), "ws": str(ws), "cc": round(v, 4), "amp": round(amp, 4), "key": key})
    with open(OUT / f"det_{sta}_{day.year}.jsonl", "a") as f:
        for d in out:
            f.write(json.dumps(d) + "\n")
    return out


def merge() -> None:
    """Turn detections into one catalogue: catalogue events keep their row, new events take their best template's."""
    cat = pd.read_csv(OUT / "comcat.csv").set_index("id")
    offs = {}
    for sta in STATIONS:
        f = OUT / f"templates_{sta}.npz"
        if f.exists():
            z = np.load(f)
            offs |= {(sta, i): o for i, o in zip(z["ids"], z["off"], strict=False)}
    rows = []
    for sta in STATIONS:
        for f in sorted(OUT.glob(f"det_{sta}_*.jsonl")):
            with open(f) as fh:
                for s in fh:
                    d = json.loads(s)
                    ev = cat.loc[d["tid"]]
                    origin = UTCDateTime(d["ws"]) - offs[(sta, d["tid"])]
                    mag = ev.mag + np.log10(max(d["amp"], 1e-6))
                    rows.append(dict(t=origin.timestamp, sta=sta, tid=d["tid"], cc=d["cc"], mag=mag, key=d["key"]))
    det = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    ct = np.array([UTCDateTime(t).timestamp for t in cat.time])
    order = np.argsort(ct)
    pos = np.clip(np.searchsorted(ct[order], det.t.values), 1, len(ct) - 1)
    near = np.where(np.abs(ct[order][pos] - det.t) < np.abs(ct[order][pos - 1] - det.t), pos, pos - 1)
    det["cat"] = np.where(np.abs(ct[order][near] - det.t) <= SAME_S, cat.index.values[order][near], "")
    det["grp"] = np.cumsum(np.r_[True, np.diff(det.t.values) > SAME_S])
    events = []
    for cid, row in cat.iterrows():
        events.append(dict(id=cid, time=row.time, latitude=row.latitude, longitude=row.longitude, depth=row.depth,
                           mag=row.mag, family=cid, source="comcat", det_cc=1.0))  # fmt: skip
    by_id = {e["id"]: e for e in events}
    keys: dict[str, dict[str, tuple[str, float]]] = {}
    for _, g in det.groupby("grp"):
        cats = [c for c in g.cat if c]
        if cats:
            e = by_id[cats[0]]
        else:
            best = g.loc[g.cc.idxmax()]
            tv = cat.loc[best.tid]
            e = dict(id=f"tm{int(best.t * 100)}", time=str(UTCDateTime(best.t)), latitude=tv.latitude,
                     longitude=tv.longitude, depth=tv.depth, mag=round(float(best.mag), 2), family=best.tid,
                     source="tm", det_cc=float(best.cc))  # fmt: skip
            events.append(e)
            by_id[e["id"]] = e
        for sta, gs in g.groupby("sta"):
            b = gs.loc[gs.cc.idxmax()]
            got = keys.setdefault(str(e["id"]), {})
            if str(sta) not in got or b.cc > got[str(sta)][1]:
                got[str(sta)] = (str(b.key), float(b.cc))
    df = pd.DataFrame(events)
    df["keys"] = [json.dumps({s: v[0] for s, v in keys.get(str(i), {}).items()}) for i in df.id]
    df.to_csv(OUT / "catalogue_tm.csv", index=False)
    print(f"{len(det)} detections; {int((df.source == 'tm').sum())} new events beside {len(cat)} ComCat events; "
          f"{int((df['keys'] != '{}').sum())} events with a stored P window")  # fmt: skip


def _windows(keys: list[str]) -> np.ndarray:
    a0, n = int((PPRE - LEAD) * PFS), int(50 * PFS)  # the catalogue_pair_cc.py window, P - 3 s for 50 s
    out = np.empty((len(keys), n), dtype=np.float16)
    for i, k in enumerate(keys):
        row = _db().execute("select data from wf where key = ?", (k,)).fetchone()
        out[i] = np.frombuffer(row[0], dtype=np.float16)[a0 : a0 + n]
    return out


def _batch_cc(wa: torch.Tensor, wb: torch.Tensor, maxlag: int) -> tuple[np.ndarray, np.ndarray]:
    wa = wa - wa.mean(dim=1, keepdim=True)
    wb = wb - wb.mean(dim=1, keepdim=True)
    wa = wa / (wa.norm(dim=1, keepdim=True) + 1e-30)
    wb = wb / (wb.norm(dim=1, keepdim=True) + 1e-30)
    nfft = 1 << (2 * wa.shape[1] - 1).bit_length()
    r = torch.fft.irfft(torch.fft.rfft(wb, n=nfft) * torch.fft.rfft(wa, n=nfft).conj(), n=nfft)
    seg = torch.cat([r[:, -maxlag:], r[:, : maxlag + 1]], dim=1).cpu().numpy().astype(np.float64)
    k = seg.argmax(axis=1)
    rows = np.arange(len(k))
    kk = np.clip(k, 1, seg.shape[1] - 2)
    y0, y1, y2 = seg[rows, kk - 1], seg[rows, kk], seg[rows, kk + 1]
    den = y0 - 2 * y1 + y2
    inner = (k > 0) & (k < seg.shape[1] - 1) & (den != 0)
    lag = k - maxlag + np.where(inner, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0)
    return seg[rows, k], lag


def pairs() -> None:
    """Candidate pairs (<= 10 km, |dM| <= 0.3, dt >= 30 d) and their best P CC at a shared station, oldest first."""
    ev = pd.read_csv(OUT / "catalogue_tm.csv")
    ev = ev[ev["keys"] != "{}"].reset_index(drop=True)
    lat, lon = np.radians(ev.latitude.values), np.radians(ev.longitude.values)
    xyz = 6371 * np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    min_cc = CC_DETECT
    while True:
        keep = (ev.source == "comcat").values | (ev.det_cc.values >= min_cc)
        n_cand = (KDTree(xyz[keep]).count_neighbors(KDTree(xyz[keep]), 10.0) - keep.sum()) // 2
        if n_cand <= MAX_CAND:
            break
        min_cc = round(min_cc + 0.05, 2)
    ev, xyz = ev[keep].reset_index(drop=True), xyz[keep]
    print(f"{len(ev)} events with a P window (new events need detection CC >= {min_cc}); {n_cand} within 10 km")
    ij = KDTree(xyz).query_pairs(10.0, output_type="ndarray")
    t = np.array([UTCDateTime(s).timestamp for s in ev.time]) / 86400
    m = ev.mag.values
    ij = ij[(np.abs(m[ij[:, 0]] - m[ij[:, 1]]) <= 0.3) & (np.abs(t[ij[:, 0]] - t[ij[:, 1]]) >= 30)]
    ij = np.where((t[ij[:, 0]] < t[ij[:, 1]])[:, None], ij, ij[:, ::-1])
    print(f"{len(ij)} candidate pairs", flush=True)
    keys = [json.loads(k) for k in ev["keys"]]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    best = np.full(len(ij), -1.0)
    blag = np.zeros(len(ij))
    bsta = np.full(len(ij), "", dtype=object)
    for sta in STATIONS:
        has = np.array([sta in k for k in keys])
        sel = np.flatnonzero(has[ij[:, 0]] & has[ij[:, 1]])
        if not len(sel):
            continue
        idx = np.flatnonzero(has)
        pos = np.full(len(ev), -1)
        pos[idx] = np.arange(len(idx))
        w = torch.from_numpy(_windows([keys[i][sta] for i in idx])).to(dev)
        for b in range(0, len(sel), 20000):
            s = sel[b : b + 20000]
            cc, lag = _batch_cc(w[pos[ij[s, 0]]].float(), w[pos[ij[s, 1]]].float(), int(5 * PFS))
            up = cc > best[s]
            best[s[up]], blag[s[up]], bsta[s[up]] = cc[up], lag[up] / PFS, sta
        print(f"  {sta}: {len(sel)} pairs", flush=True)
    a, b = ij[:, 0], ij[:, 1]
    p = pd.DataFrame(dict(ia=ev.id.values[a], ib=ev.id.values[b], t1=ev.time.values[a], t2=ev.time.values[b],
                          m1=m[a], m2=m[b], lat=ev.latitude.values[a], lon=ev.longitude.values[a], pref=bsta,
                          pcc=best.round(4), plag=blag.round(4)))  # fmt: skip
    p = p[p.pcc >= P_KEEP].reset_index(drop=True)
    # P windows start at their detection, T windows at origin + travel time: move the P lag to the origin frame
    by = ev.set_index("id")

    def lead(eid: str, *, sta: str) -> float:
        return UTCDateTime(json.loads(by.loc[eid, "keys"])[sta].split("/")[2]) - UTCDateTime(by.loc[eid, "time"])

    p["plag"] = [round(r.plag + lead(r.ib, sta=r.pref) - lead(r.ia, sta=r.pref), 4) for r in p.itertuples()]
    p.to_csv(OUT / "pairs_p.csv", index=False)
    print(f"{int((p.pcc >= P_CC).sum())} pairs with P CC >= {P_CC}")


def _hyd_coords() -> dict[str, tuple[float, float]]:
    inv = _client("IRIS").get_stations(
        network="IM", station=",".join(HYD), channel="EDH", starttime=UTCDateTime(2015, 1, 1)
    )
    return {s.code: (s.latitude, s.longitude) for net in inv for s in net}


def tfetch() -> None:
    """Fetch the H08 south T windows of every event in a P-confirmed pair, as catalogue_pair_cc.py does."""
    p = pd.read_csv(OUT / "pairs_p.csv")
    p = p[p.pcc >= P_CC]
    ev = pd.read_csv(OUT / "catalogue_tm.csv").set_index("id")
    hc = _hyd_coords()
    jobs = []
    for eid in sorted(set(p.ia) | set(p.ib)):
        e = ev.loc[eid]
        t = UTCDateTime(e.time)
        for h in HYD:
            tt = gps2dist_azimuth(e.latitude, e.longitude, *hc[h])[0] / 1000 / 1.51
            jobs.append(
                dict(dc="IRIS", net="IM", sta=h, cha="EDH", t0=t + tt - 400, t1=t + tt + 500, key=f"t/{h}/{eid}")
            )
    print(f"{len(jobs)} T windows for {len(set(p.ia) | set(p.ib))} events", flush=True)
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda j: _get(**j) is not None, jobs))
    print(f"{sum(got)} held")


def tcc() -> None:
    """T CC, SNR and P-corrected delay per P-confirmed pair, element and band, as catalogue_pair_cc.py computes them."""
    p = pd.read_csv(OUT / "pairs_p.csv")
    p = p[p.pcc >= P_CC]
    ev = pd.read_csv(OUT / "catalogue_tm.csv").set_index("id")
    hc = _hyd_coords()
    rows = []
    for _, r in p.iterrows():
        for h in HYD:
            trs = []
            for eid in (r.ia, r.ib):
                row = _db().execute("select data from wf where key = ?", (f"t/{h}/{eid}",)).fetchone()
                if not row or not row[0]:
                    break
                trs.append((read(io.BytesIO(row[0]))[0], UTCDateTime(ev.loc[eid].time)))
            if len(trs) < 2:
                continue
            e = ev.loc[r.ia]  # both windows take the older event's travel time, as catalogue_pair_cc.py does
            dkm = gps2dist_azimuth(e.latitude, e.longitude, *hc[h])[0] / 1000
            tt = dkm / 1.51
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
                k = min(len(x) for x in w)
                if k < int(190 * sr):
                    continue
                cc, lag = (v[0] for v in _batch_cc(*(torch.from_numpy(x[:k])[None] for x in w), int(10 * sr)))
                rows.append(dict(ia=r.ia, ib=r.ib, t1=r.t1, t2=r.t2, hyd=h, dist_km=round(dkm, 1),
                                 band=f"{band[0]}-{band[1]}", t_snr=round(min(snr), 2), t_cc=round(cc, 4),
                                 t_lag=round(lag / sr, 4), t_delay_corr=round(lag / sr - r.plag, 4)))  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "pairs_t.csv", index=False)
    print(f"{len(rows)} pair-element-band rows")


def _pairs_fit(box: tuple[float, float, float, float] | None, *, hyd: str | None = None) -> pd.DataFrame:
    d = pd.read_csv(OUT / "pairs_t.csv")
    d = d[(d.band == FIT_BAND) & (d.t_cc >= T_CC)]
    if hyd:
        d = d[d.hyd == hyd]
    if box:
        ev = pd.read_csv(OUT / "catalogue_tm.csv").set_index("id")
        inb = (ev.latitude.between(box[0], box[1]) & ev.longitude.between(box[2], box[3])).to_dict()
        d = d[d.ia.map(inb) & d.ib.map(inb)]
    return d.groupby(["ia", "ib"]).agg(t1=("t1", "first"), t2=("t2", "first"), delay=("t_delay_corr", "median"),
                                       dist=("dist_km", "mean"), n_el=("hyd", "nunique")).reset_index()  # fmt: skip


def _ols(g: pd.DataFrame) -> dict:
    lref = gps2dist_azimuth(*NIAS, *_hyd_coords()["H08S1"])[0] / 1000
    y = g.delay.values * lref / g.dist.values
    t0 = UTCDateTime(2015, 1, 1)
    t1 = np.array([(UTCDateTime(s) - t0) / 86400 / YEAR for s in g.t1])
    t2 = np.array([(UTCDateTime(s) - t0) / 86400 / YEAR for s in g.t2])
    w = 2 * np.pi
    X = np.column_stack([t2 - t1, np.sin(w * t2) - np.sin(w * t1), np.cos(w * t2) - np.cos(w * t1)])
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    xtx = np.linalg.inv(X.T @ X)
    se_ols = np.sqrt(np.diag(xtx * (e @ e) / (n - k)))
    ids = pd.Index(sorted(set(g.ia) | set(g.ib)))
    a, b = ids.get_indexer(g.ia), ids.get_indexer(g.ib)
    _, lab = connected_components(coo_matrix((np.ones(n), (a, b)), shape=(len(ids), len(ids))), directed=False)
    cl = lab[a]
    meat = sum(np.outer(X[cl == c].T @ e[cl == c], X[cl == c].T @ e[cl == c]) for c in np.unique(cl))
    G = len(np.unique(cl))
    se_cr = np.sqrt(np.diag(xtx @ meat @ xtx * G / (G - 1) * (n - 1) / (n - k)))
    rss1 = float(((y - X[:, :1] @ np.linalg.lstsq(X[:, :1], y, rcond=None)[0]) ** 2).sum())
    p_season = float(stats.f.sf(((rss1 - e @ e) / 2) / ((e @ e) / (n - k)), 2, n - k))
    return dict(n=n, events=len(ids), G=G, cl=cl, t1=t1, t2=t2, lref=lref, trend=beta[0], se=se_cr[0],
                se_ols=se_ols[0], amp=np.hypot(beta[1], beta[2]), p_season=p_season, beta=beta)  # fmt: skip


def fit(box: tuple[float, float, float, float] | None = None) -> None:
    """Fit trend and annual cycle to the pair delays with cluster-robust errors; apply the frozen call."""
    if box:
        print(f"both events inside {box}")
    g = _pairs_fit(box)
    r = _ols(g)
    trend, se, G = r["trend"], r["se"], r["G"]
    mk, mk_se = trend / S_PER_K * 1000, se / abs(S_PER_K) * 1000
    tcrit = stats.t.ppf(0.975, G - 1)
    print(f"pairs {r['n']} ({g.n_el.mean():.2f} elements each), events {r['events']}, clusters {G}; "
          f"span {r['t1'].min() + 2015:.1f}-{r['t2'].max() + 2015:.1f}; path scaled to {r['lref']:.0f} km")  # fmt: skip
    print(f"trend {trend * 1000:.2f} ms/yr; SE OLS {r['se_ols'] * 1000:.2f}, cluster-robust {se * 1000:.2f}")
    print(f"  as path-mean temperature {mk:+.2f} +- {mk_se:.2f} mK/yr (95% {mk - tcrit * mk_se:+.2f} to "
          f"{mk + tcrit * mk_se:+.2f})")  # fmt: skip
    print(f"annual amplitude {r['amp'] * 1000:.1f} ms; F test against trend only p = {r['p_season']:.2g}")
    print(f"trend resolved (|t| >= 2, cluster-robust): {abs(trend / se) >= 2}; warming sign: {trend < 0}")
    inside = mk - tcrit * mk_se <= WU_MK_YR <= mk + tcrit * mk_se
    print(f"Wu et al. 2020's {WU_MK_YR} mK/yr (2005-2016) inside our 95% interval: {inside}")


def robust() -> None:
    """Per-element and leave-one-cluster-out refits of the Nias-box fit; apply the frozen robustness call."""
    ok = []
    for h in HYD:
        r = _ols(_pairs_fit(NIAS_BOX, hyd=h))
        mk = r["trend"] / S_PER_K * 1000
        print(f"{h}: pairs {r['n']}, {mk:+.2f} mK/yr, t {r['trend'] / r['se']:+.2f}, cycle p {r['p_season']:.2g}")
        ok.append((r["trend"] < 0, abs(r["trend"] / r["se"]) >= 2))
    g = _pairs_fit(NIAS_BOX)
    cl = _ols(g)["cl"]
    drops = []
    for c in np.unique(cl):
        r = _ols(g[cl != c].reset_index(drop=True))
        drops.append((r["trend"] / S_PER_K * 1000, r["trend"] / r["se"]))
    mks, ts = np.array(drops).T
    print(f"leave-one-out ({len(drops)} drops): {mks.min():+.2f} to {mks.max():+.2f} mK/yr, t {ts.min():+.2f} to "
          f"{ts.max():+.2f}; warming in {(mks > 0).sum()}, |t| >= 2 in {(np.abs(ts) >= 2).sum()}")  # fmt: skip
    el = all(s for s, _ in ok) and sum(r for _, r in ok) >= 2
    lo = (mks > 0).all() and (np.abs(ts) >= 2).mean() >= 0.9
    print(f"elements pass: {el}; leave-one-out pass: {lo}; robust: {el and lo}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stage, a = sys.argv[1], sys.argv[2:]
    torch.set_num_threads(4)
    if stage == "scan":
        scan(a[0], year=int(a[1]))
    else:
        {"catalogue": catalogue, "templates": templates, "merge": merge, "pairs": pairs, "tfetch": tfetch,
         "tcc": tcc, "fit": fit, "fit_nias": lambda: fit(box=NIAS_BOX), "robust": robust}[stage]()  # fmt: skip
