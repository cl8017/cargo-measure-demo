# -*- coding: utf-8 -*-
"""analyze_cargo_dist.py — 分析载货车上的货物分布: 2D 密度图, 数聚集块.
目标: 确认有多少个吨袋(每个 ~1m³), 它们怎么排列(几层?每层几个?)."""
import numpy as np
import laspy

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las"

# 载货车中心(从 cargo_delivery): (2.48, -21.42), L=16.12, W=2.83
V_CX, V_CY = 2.48, -21.42

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
print(f"全场景: {len(pts):,} pts")

# 载货车 bbox(放宽): 中心 ±10m x ±15m, 地面以上 0-4m
mask = (np.abs(pts[:, 0] - V_CX) < 10) & (np.abs(pts[:, 1] - V_CY) < 15) & (pts[:, 2] > -1) & (pts[:, 2] < 4)
zone = pts[mask]
print(f"载货车区域(放宽): {len(zone):,} pts")
print(f"  x: {zone[:,0].min():.1f}~{zone[:,0].max():.1f}")
print(f"  y: {zone[:,1].min():.1f}~{zone[:,1].max():.1f}")
print(f"  z: {zone[:,2].min():.2f}~{zone[:,2].max():.2f}")

# 5cm 下采样
comb = (np.floor(zone / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = zone[idx]
print(f"下采样后: {len(ds):,} pts")

# z 分层直方图(看几层)
z = ds[:, 2]
hist, edges = np.histogram(z, bins=12, range=(-0.5, 3.5))
print("\nz 分层直方图:")
for h, e1, e2 in zip(hist, edges[:-1], edges[1:]):
    pct = h / len(ds) * 100
    bar = '#' * int(pct / 2)
    print(f"  z {e1:4.1f}-{e2:4.1f}: {pct:5.1f}%  {bar}")

# 2D 密度图 (0.25m 网格), 统计非空格子, 找聚集块
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

cell = 0.25
xi = np.floor((ds[:, 0] - ds[:, 0].min()) / cell).astype(int)
yi = np.floor((ds[:, 1] - ds[:, 1].min()) / cell).astype(int)
nx, ny = xi.max() + 1, yi.max() + 1
grid = np.zeros((nx, ny), dtype=np.float32)
np.add.at(grid, (xi, yi), 1)
print(f"\n2D 网格: {nx} x {ny} cells, 非空格子: {(grid > 0).sum()}")

# 找出"鼓包"中心: 局部密度峰(模拟吨袋顶点)
from scipy import ndimage
g = grid.copy()
# 高斯平滑找峰
sg = ndimage.gaussian_filter(g.astype(float), sigma=0.8)
# 局部极大
from scipy.ndimage import maximum_filter
mx = maximum_filter(sg, size=5)
peaks = (sg == mx) & (sg > 15)
peak_ys, peak_xs = np.nonzero(peaks)
print(f"检测到密度峰(可能吨袋): {len(peak_ys)} 个")

# 画 2D 密度图
fig, ax = plt.subplots(1, 1, figsize=(16, 6))
im = ax.imshow(grid.T, origin="lower", cmap="hot", aspect="auto",
               extent=[ds[:,0].min(), ds[:,0].max(), ds[:,1].min(), ds[:,1].max()])
ax.scatter(ds[peak_ys, 0], ds[peak_ys, 1], marker='x', c='cyan', s=60, lw=1.5)
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title(f"载货车区域 2D 密度图 (0.25m 网格) — 检测到 {len(peak_ys)} 个峰")
plt.colorbar(im, label="points/cell")
out = r"C:\code\coding-test\measure_demo\output\cargo_dist_map.png"
plt.savefig(out, dpi=100, bbox_inches="tight")
print(f"密度图 -> {out}")
