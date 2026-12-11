"""#114's programmes on the GPU (Metal, through MLX): one thread scores a word at one (offset, interrupter shift) in
float32 log space, a second runs the state DP. Callers rescore offsets near a selection boundary with #114's float64
programme, so results match #114 except at exact ties across a top-list cut.
"""

from functools import cache

import mlx.core as mx
import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.shared_engines import compiled_prefilter as r114

# float32 error measured below 1e-5 per difference on segments 7 and 15; TOL keeps a hundredfold margin
TOL, MAXS, BATCH = 1e-3, 160, 1 << 25
# MLX keeps freed buffers for reuse without limit; several workers on one machine ran it out of memory in #124
mx.set_cache_limit(256 << 20)

_HEADER = """
inline int pm(int x) { return ((x % 29) + 29) % 29; }
"""

_LL = """
    uint gid = thread_position_in_grid.x;
    int nslot = params[0], nj = params[1], sign = params[2], ks = params[3];
    if (gid >= uint(nslot * nj)) return;
    int j = gid / nslot, q = gid % nslot;
    int it = slot_item[q], e = offs[j] - slot_s[q];
    float v = -INFINITY;
    if (e >= 0) {
        int a = r_start[it], n = r_len[it];
        if (r_tab[it]) {
            int code = 0, mult = 1;
            for (int i = 0; i < n - 1; i++) {
                int d = sign * (cols_c[a + i + 1] - cols_c[a + i])
                    - ks * (k[cols_k[a + i + 1] + e] - k[cols_k[a + i] + e]);
                code += pm(d) * mult;
                mult *= 29;
            }
            v = tables[tbase[n] + code];
        } else {
            int rel[64];
            int prev = -1, acc = 0, nfree = 0;
            for (int i = 0; i < n; i++) {
                int qk = cols_k[a + i];
                if (qk < 0) { rel[i] = -1; continue; }
                if (prev >= 0) {
                    acc += sign * pm(cols_c[a + i] - cols_c[a + prev]) - ks * (k[qk + e] - k[cols_k[a + prev] + e]);
                }
                rel[i] = pm(acc);
                prev = i;
                nfree++;
            }
            float lp[29];
            float m = -INFINITY;
            int nfirst = nfree ? 29 : 1;
            for (int f = 0; f < nfirst; f++) {
                int x0 = rel[0] < 0 ? 0 : (f + rel[0]) % 29;
                float s = lu[x0];
                if (n > 1) {
                    int x1 = rel[1] < 0 ? 0 : (f + rel[1]) % 29;
                    s += lb[x0 * 29 + x1];
                    int p2 = x0, p1 = x1;
                    for (int i = 2; i < n; i++) {
                        int x = rel[i] < 0 ? 0 : (f + rel[i]) % 29;
                        s += lt[(p2 * 29 + p1) * 29 + x];
                        p2 = p1;
                        p1 = x;
                    }
                }
                lp[f] = s;
                m = max(m, s);
            }
            float tot = 0.0f;
            for (int f = 0; f < nfirst; f++) tot += exp2(lp[f] - m);
            v = m + log2(tot);
        }
    }
    ll[gid] = v;
"""

_DP = """
    uint j = thread_position_in_grid.x;
    int nslot = params[0], nj = params[1], m = params[2], nf = params[3], dense = params[4], origin = params[5];
    if (j >= uint(nj)) return;
    int o = offs[j];
    float dp[160], nw[160];
    for (int s = 0; s <= nf; s++) dp[s] = -INFINITY;
    dp[0] = 0.0f;
    int it = 0;
    while (it < m) {
        int w = word[it], reach_w = reach[w];
        for (int s = 0; s <= nf; s++) nw[s] = -INFINITY;
        while (it < m && word[it] == w) {
            for (int s = 0; s <= reach_w; s++) {
                if (dp[s] > -INFINITY && o - s >= 0) {
                    int at = dense ? (o - s - origin) * nslot + it : j * nslot + slot_base[it] + s;
                    float v = dp[s] + ll[at];
                    int t = s + r[it];
                    if (v > nw[t]) nw[t] = v;
                }
            }
            it++;
        }
        for (int s = 0; s <= nf; s++) dp[s] = nw[s];
    }
    float best = -INFINITY;
    for (int s = 0; s <= nf; s++) best = max(best, dp[s]);
    out[j] = best;
"""


@cache
def _kernels() -> tuple:
    ll = mx.fast.metal_kernel(
        name="word_ll",
        input_names=[
            "params",
            "offs",
            "slot_item",
            "slot_s",
            "r_start",
            "r_len",
            "r_tab",
            "cols_c",
            "cols_k",
            "k",
            "tables",
            "tbase",
            "lu",
            "lb",
            "lt",
        ],
        output_names=["ll"],
        source=_LL,
        header=_HEADER,
    )
    dp = mx.fast.metal_kernel(
        name="state_dp",
        input_names=["params", "offs", "word", "reach", "r", "slot_base", "ll"],
        output_names=["out"],
        source=_DP,
    )
    return ll, dp


@cache
def _model(excl: int) -> tuple[mx.array, ...]:
    lu, lb, lt = r99._flat(excl=excl)
    sizes = [0, 0] + [lp.N ** (n - 1) for n in range(2, r99.TABLED + 1)]
    tbase = np.concatenate([[0], np.cumsum(sizes)])[:-1]
    tables = np.concatenate([r99.table(excl=excl, length=n) for n in range(2, r99.TABLED + 1)])
    return (*tuple(mx.array(a.astype(np.float32)) for a in (tables, lu, lb, lt)), mx.array(tbase.astype(np.int32)))


def i32(a) -> mx.array:
    """Return an integer array as the kernels read it."""
    return mx.array(np.asarray(a, dtype=np.int32))


def key(k: np.ndarray) -> mx.array:
    """Return a key stream as the kernels read it."""
    return i32(a=k)


def scores(
    c: np.ndarray, widx: np.ndarray, k: mx.array, form: str, offs: np.ndarray, excl: int, signs: bool = False
) -> np.ndarray:
    """Return #114's programme score at each offset, at float32 precision; signs frees each word's key sign (#160)."""
    sign, ks = r91.FORMS[form]
    word, r, start, length, tab, reach, cols_c, cols_k = r114.items(c=c, widx=widx)
    nf = int((c == lp.F).sum())
    if nf >= MAXS:
        raise ValueError(f"{nf} interrupters exceed the kernel's {MAXS - 1}")
    # contiguous offsets score each (item, key offset) once, in rows of key offsets from lo - nf; sparse ones per shift
    dense = len(offs) > 1 and offs[-1] - offs[0] + 1 == len(offs)
    span = np.ones(len(word), dtype=np.int64) if dense else reach[word] + 1
    base = np.concatenate([[0], np.cumsum(span)])[:-1]
    nslot = int(span.sum())
    slot_item = np.repeat(np.arange(len(word)), span)
    slot_s = np.arange(nslot) - np.repeat(base, span)
    tables, lu, lb, lt, tbase = _model(excl=excl)
    fixed = [i32(a=slot_item), i32(a=slot_s), i32(a=start), i32(a=length), i32(a=tab), i32(a=cols_c), i32(a=cols_k)]
    dpin = [i32(a=word), i32(a=reach), i32(a=r), i32(a=base)]
    kll, kdp = _kernels()
    step = max(1, BATCH // nslot - nf)
    out = np.empty(len(offs))
    for a in range(0, len(offs), step):
        o = i32(a=offs[a : a + step])
        nj = o.shape[0]
        origin = int(offs[a]) - nf
        rows = i32(a=np.arange(origin, int(offs[a]) + nj)) if dense else o
        nrow = rows.shape[0]
        lls = [
            kll(
                inputs=[i32(a=[nslot, nrow, sign, kw]), rows, *fixed, k, tables, tbase, lu, lb, lt],
                grid=(nslot * nrow, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(nslot * nrow,)],
                output_dtypes=[mx.float32],
            )[0]
            for kw in ((ks, -ks) if signs else (ks,))
        ]
        ll = lls[0] if len(lls) == 1 else mx.maximum(lls[0], lls[1])
        (best,) = kdp(
            inputs=[i32(a=[nslot, nj, len(word), nf, int(dense), origin]), o, *dpin, ll],
            grid=(nj, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(nj,)],
            output_dtypes=[mx.float32],
        )
        out[a : a + nj] = np.array(best)
    return out / (len(c) - len(np.unique(widx)))
