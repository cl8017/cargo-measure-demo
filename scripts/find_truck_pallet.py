# -*- coding: utf-8 -*-
"""find_truck_pallet.py — 找"车上 2排x10个 吨袋阵列".
策略: 在 0.3-2.5m 高度带, 把点云按 0.5m 网格统计密度,
找"规整矩形阵列"(10 x 2 的鼓包排布) — 那就是装满吨袋的车."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0 if 'red' in las.point_format.dimension_names else None
print(f"载货车_colorized: {len(pts):,} pts")

# 0.3-2.5m 高度带 (吨袋带), 5cm 下采样
sel = (pts[:, 2] > 0.3) & (pts[:, 2] < 2.5)
sub = pts[sel]
comb = (np.floor(sub / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = sub[idx]
print(f"0.3-2.5m 带下采样: {len(ds):,} pts")

# 0.4m 网格密度图
cell = 0.4
x0, y0 = ds[:, 0].min(), ds[:, 1].min()
xi = np.floor((ds[:, 0] - x0) / cell).astype(int)
yi = np.floor((ds[:, 1] - y0) / cell).astype(int)
nx, ny = xi.max() + 1, yi.max() + 1
grid = np.zeros((nx, ny), dtype=np.float32)
np.add.at(grid, (xi, yi), 1)

# 滑动窗口找"10x2 阵列": 窗口约 10m x 2.5m (25x6 格)
# 用密度阈值 + 连通域找吨袋群
from scipy import ndimage
dense = grid > 150  # 每 0.16m² 超过 150 点 = 有物体
labeled, n = ndimage.label(dense)
print(f"高密度连通域: {n} 个")

# 对每个连通域, 看它的形状是否像"车+吨袋"(长条 10x2.5m)
results = []
for i in range(1, n + 1):
    mask = labeled == i
    ys, xs = np.nonzero(mask)
    L_cells, W_cells = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    L, W = L_cells * cell, W_cells * cell
    area = L * W
    n_pts = int(grid[mask].sum())
    # 车+吨袋: 长 8-15m, 宽 2-4m, 长宽比 3-6, 点足够多
    ratio = max(L, W) / max(min(L, W), 0.1)
    is_truck = (8 < max(L, W) < 15) and (2 < min(L, W) < 4.5) and ratio > 3
    results.append({
        "id": i, "pts": n_pts, "L": round(L, 1), "W": round(W, 1),
        "ratio": round(ratio, 1), "area": round(area, 1),
        "cx": round(x0 + (xs.min() + xs.max()) / 2 * cell, 1),
        "cy": round(y0 + (ys.min() + ys.max()) / 2 * cell, 1),
        "is_truck": is_truck,
    })

results.sort(key=lambda r: -r["pts"])
print(f"\n{'id':<4} {'pts':>8} {'LxW':>10} {'ratio':>6} {'中心(x,y)':>16} 判断")
for r in results[:25]:
    mark = "🚚载货车?" if r["is_truck"] else ""
    print(f"{r['id']:<4} {r['pts']:>8,} {r['L']}x{r['W']} {r['ratio']:>6} "
          f"({r['cx']:6.1f},{r['cy']:6.1f})  {mark}")

with open(os.path.join(OUT, "truck_candidates.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> {os.path.join(OUT, 'truck_candidates.json')}")
