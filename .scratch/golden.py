import sys

import numpy as np

sys.path.insert(0, "/workspace/quickadapter/user_data/strategies")
import Utils as u

idx = np.array([0, 2, 16, 19, 27, 28, 30], dtype=np.int64)
known = np.arange(36, dtype=np.int64)
for label, neighbors, alpha, smin, smax in [
    ("A", 1, 0.5, 0.0, 10.0),
    ("B", 1, 0.5, 5.0, 10.0),
    ("C", 1, 0.5, 0.0, 1.0),
    ("D", 3, 0.5, 0.0, 10.0),
]:
    print(label, u._compute_knn_pivot_sigma_availability(idx, known, neighbors, alpha, smin, smax, 36).tolist())
print("largest strict", u._largest_radius_below_cap(0.5, 10.0, 100, strict=True))
print("largest non strict", u._largest_radius_below_cap(0.5, 10.0, 100, strict=False))
print("largest capped", u._largest_radius_below_cap(0.5, 100.0, 10, strict=True))
positions = np.array([0, 5, 20, 40], dtype=np.int64)
for label, raw, kth in [("cap", 10.0, 10.0), ("floor", 0.0, 0.0), ("middle", 5.0, 10.0)]:
    w = u._pivot_radius_window(1.0, raw, 0.0, 10.0, positions, 5, kth, 50)
    print(label, w)
