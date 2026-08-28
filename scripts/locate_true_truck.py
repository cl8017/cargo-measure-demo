# -*- coding: utf-8 -*-
"""locate_true_truck.py — 定位真实货车 (车厢底 z≈-0.59m).
从水平面分析已知: 车厢底在 z≈-0.59, 沿 x 5-17, y -1~1.
用这个特征精确定位完整货车并分割货物."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
comb = (np.floor(pts / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]
ds_rgb = rgb[idx]

# 地面
hist, edges = np.histogram(ds[:, 2], bins=60)
z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2
print(f"地面 z={z_ground:.2f}")

# 找所有 z 在 -0.7~-0.4 的水平平面点 (车厢底带)
floor_band = (ds[:, 2] > -0.7) & (ds[:, 2] < -0.4)
floor_pts = ds[floor_band]
print(f"车厢底带(z -0.7~-0.4)点: {len(floor_pts):,}")

# 用 0.3m 网格聚合同一平面的点, 再找长条
from collections import defaultdict
cell = 0.3
x0, y0 = floor_pts[:,0].min(), floor_pts[:,1].min()
gx = np.floor((floor_pts[:,0]-x0)/cell).astype(int)
gy = np.floor((floor_pts[:,1]-y0)/cell).astype(int)
cells = defaultdict(int)
for i in range(len(floor_pts)):
    cells[(gx[i], gy[i])] += 1

# 找连续长条: 对网格做连通域
import numpy as np
# 构建布尔网格
ngx = gx.max()+1; ngy = gy.max()+1
grid = np.zeros((ngx, ngy), dtype=bool)
for (cx, cy), v in cells.items():
    grid[cx, cy] = v > 5  # 每格>5点才算

from scipy import ndimage
labeled, n = ndimage.label(grid)
print(f"车厢底连通域: {n} 个")

for i in range(1, n+1):
    ys, xs = np.nonzero(labeled == i)
    L = (xs.max()-xs.min()+1) * cell
    W = (ys.max()-ys.min()+1) * cell
    npts = sum(cells.get((xs[j], ys[j]), 0) for j in range(len(xs)))
    if L > 5:
        wx0 = x0 + xs.min()*cell
        wx1 = x0 + xs.max()*cell + cell
        wy0 = y0 + ys.min()*cell
        wy1 = y0 + ys.max()*cell + cell
        print(f"  域{i}: L={L:.1f} W={W:.1f} 点={npts}  x[{wx0:.1f},{wx1:.1f}] y[{wy0:.1f},{wy1:.1f}]")
        if L > 8 and W < 4:
            # 这就是货车车厢底!
            print(f"    ← 货车车厢底! z≈-0.59")
