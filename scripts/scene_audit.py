# -*- coding: utf-8 -*-
"""scene_audit.py — 全场景审计: 找所有'水平聚集块'(潜在车辆/货堆), 评估每个的尺寸和 z 结构.
目的: 确认 20 个吨袋在哪, 是不是在一辆车上."""
import numpy as np
import laspy

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
print(f"全场景: {len(pts):,} pts, z: {pts[:,2].min():.1f}~{pts[:,2].max():.1f}")

# 下采样 10cm(审计用)
comb = (np.floor(pts / 0.10).astype(np.int64) * np.array([10000000, 10000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]
print(f"下采样10cm: {len(ds):,} pts")

# 地面 = z < 0.5
off = ds[ds[:, 2] >= 0.5]
print(f"离地: {len(off):,} pts")

# 用 DBSCAN 粗聚类全场景离地点(找大块)
from sklearn.cluster import DBSCAN
sub = off[np.random.RandomState(0).choice(len(off), min(300000, len(off)), replace=False)]
labels = DBSCAN(eps=1.0, min_samples=100, n_jobs=-1).fit_predict(sub[:, :2])
n = labels.max() + 1
print(f"粗聚类: {n} 个块")

# 每个块的 bbox 和 z 结构
results = []
for lb in range(n):
    m = labels == lb
    c = sub[m]
    if len(c) < 2000:
        continue
    x0, x1 = c[:, 0].min(), c[:, 0].max()
    y0, y1 = c[:, 1].min(), c[:, 1].max()
    z0, z1 = c[:, 2].min(), c[:, 2].max()
    L, W = x1 - x0, y1 - y0
    H = z1 - z0
    area = L * W
    # 载货车形态: 长条, 高度适中
    ratio = max(L, W) / max(min(L, W), 0.5)
    is_truck = (5 < max(L, W) < 22) and (1.5 < min(L, W) < 4) and ratio > 2 and H < 5
    results.append({
        "lb": lb, "pts": len(c), "x": (x0 + x1) / 2, "y": (y0 + y1) / 2,
        "L": L, "W": W, "H": H, "area": area, "ratio": ratio,
        "z0": z0, "z1": z1, "is_truck": is_truck,
    })

results.sort(key=lambda r: -r["pts"])
print(f"\n{'块':<4} {'pts':>7} {'中心x':>7} {'中心y':>7} {'LxW':>12} {'H':>5} {'长宽比':>6} 判断")
for r in results[:20]:
    judge = "🚚载货车" if r["is_truck"] else ("📦货堆" if r["H"] > 5 else "物体")
    print(f"{r['lb']:<4} {r['pts']:>7,} {r['x']:>7.1f} {r['y']:>7.1f} "
          f"{r['L']:.1f}x{r['W']:.1f} {r['H']:>5.1f} {r['ratio']:>6.1f}  {judge}")
