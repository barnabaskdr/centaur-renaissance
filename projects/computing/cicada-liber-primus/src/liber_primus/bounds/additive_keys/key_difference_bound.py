"""Best possible key-difference distribution: the non-negative dk on 29 values, summing to 1, whose convolution with
the plaintext difference distribution best fits the unsolved pages' ciphertext differences (c = p + k; p - k mirrors
it).
"""

from collections import Counter

import numpy as np
from scipy.optimize import nnls

from liber_primus.core import gematria as lp

N = 29
segs = lp.segments()
plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
c = Counter((s[j] - s[j - 1]) % N for s in plain for j in range(1, len(s)))
dp = np.array([c[k] for k in range(N)], dtype=float)
dp /= dp.sum()
unsolved = [[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED]
oc = Counter((s[j] - s[j - 1]) % N for s in unsolved for j in range(1, len(s)))
obs = np.array([oc[k] for k in range(N)], dtype=float)
n = obs.sum()
M = np.array([[dp[(b - a) % N] for a in range(N)] for b in range(N)])  # column a: key difference a
w = 1 / np.sqrt(np.maximum(obs, 1) / n)  # chi-square-like weighting
A = np.vstack([M * w[:, None], 1e3 * np.ones(N)])
y = np.concatenate([obs / n * w, [1e3]])
dk, _ = nnls(A, y)
pred = M @ dk
chi = float(np.sum((obs - n * pred) ** 2 / (n * pred)))
print(f"plaintext difference shares: min {dp.min():.4f} at d {int(dp.argmin())}, d=0 {dp[0]:.4f}")
print(
    f"best-fit key-difference distribution: predicted doublet {pred[0]:.4f} (observed {obs[0] / n:.4f}); "
    f"chi-square {chi:.1f} (df 28, 5% critical about 40.3)"
)
print(f"lowest doublet any key-difference distribution can give = min plaintext difference share = {dp.min():.4f}")
print("best-fit dk mass by key difference (top 6):", [(int(k), round(float(dk[k]), 3)) for k in np.argsort(-dk)[:6]])
