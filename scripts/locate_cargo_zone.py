# -*- coding: utf-8 -*-
"""locate_cargo_zone.py — 精定位车厢+货物区 (车头左侧 x 3.5-16, y -10~0).
分析该区域的 z 结构和吨袋排布."""
import numpy as np
import laspy
import json, os
from collections import Counter, defaultdict

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

# 候选货物区 (基于上一步): x 3.5-16, y -10~1
X0, X1, Y0, Y1 = 3.0, 16.5, -10.5, 1.5
sel = (pts[:, 0] > X0) & (pts[:, 0] < X1) & (pts[:, 1] > Y0) & (pts[:, 1] < Y1) & (pts[:, 2] > 0.1) & (pts[:, 2] < 3.5)
sub = pts[sel]
sub_rgb = rgb[sel]
print(f"候选货物区 (x {X0}-{X1}, y {Y0}-{Y1}): {len(sub):,} pts")

# z 分布
z = sub[:, 2]
hist, edges = np.histogram(z, bins=14, range=(0, 3.5))
print("\nz 直方图 (吨袋应集中 0.5-2m):")
for h, e1, e2 in zip(hist, edges[:-1], edges[1:]):
    pct = h / len(sub) * 100
    bar = '#' * int(pct / 2)
    print(f"  z {e1:.2f}-{e2:.2f}: {pct:5.1f}%  {bar}")

# 0.5m 网格, 看吨袋鼓包
cell = 0.5
x0, y0 = X0, Y0
xi = np.floor((sub[:, 0]-x0)/cell).astype(int)
yi = np.floor((sub[:, 1]-y0)/cell).astype(int)
grid = Counter(zip(xi, yi))
# 找高密度格(吨袋顶, >200点/0.25m²)
peaks = {k: v for k, v in grid.items() if v > 150}
print(f"\n0.5m 格高密度峰(>150点): {len(peaks)} 个")

# 按 2D 位置排序打印
# 转成数组, 聚类成"吨袋"
peak_cells = np.array([[x0 + k[0]*cell + 0.25, y0 + k[1]*cell + 0.25] for k in peaks])
if len(peak_cells):
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=0.9, min_samples=2).fit_predict(peak_cells)
    n = labels.max() + 1 if len(labels) else 0
    print(f"峰聚类(吨袋): {n} 个")
    for lb in range(n):
        m = labels == lb
        c = peak_cells[m]
        if len(c) < 2:
            continue
        cx, cy = c[:, 0].mean(), c[:, 1].mean()
        # 该簇的点数
        in_c = (np.abs(sub[:, 0]-cx) < 0.8) & (np.abs(sub[:, 1]-cy) < 0.8)
        print(f"  簇{lb}: 中心({cx:5.1f},{cy:5.1f}) 峰数{len(c)} 总点{in_c.sum():,}")

# 保存
with open(os.path.join(OUT, "cargo_zone_info.json"), "w", encoding="utf-8") as f:
    json.dump({
        "bbox": [X0, X1, Y0, Y1],
        "n_pts": int(len(sub)),
        "n_peaks": len(peaks),
    }, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> {os.path.join(OUT, 'cargo_zone_info.json')}")
