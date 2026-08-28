# -*- coding: utf-8 -*-
"""refine_bigbags.py — 精分割载货车上的吨袋.
已知: 载货车在 (2~9, -22~-20), 吨袋在 z 0.5-2.5m, 每个 ~1m³.
目标: 用 5cm 点云 + 网格化密度分块, 准确数出吨袋数并测量尺寸."""
import numpy as np
import laspy
import json, os

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])

# 聚焦载货车区域: x 0~10, y -25~-18, z 0~3 (车上吨袋带)
mask = (pts[:, 0] > 0) & (pts[:, 0] < 10) & (pts[:, 1] > -25) & (pts[:, 1] < -18) & (pts[:, 2] > -1) & (pts[:, 2] < 3.5)
zone = pts[mask]
print(f"载货车聚焦区: {len(zone):,} pts")

# 5cm 下采样
comb = (np.floor(zone / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = zone[idx]
print(f"下采样5cm: {len(ds):,} pts")
print(f"x: {ds[:,0].min():.1f}-{ds[:,0].max():.1f} y: {ds[:,1].min():.1f}-{ds[:,1].max():.1f} z: {ds[:,2].min():.2f}-{ds[:,2].max():.2f}")

# z 分层
z = ds[:, 2]
hist, edges = np.histogram(z, bins=10, range=(z.min(), z.max()))
print("\nz 分层:")
for h, e1, e2 in zip(hist, edges[:-1], edges[1:]):
    print(f"  z {e1:4.2f}-{e2:4.2f}: {h:>6,} pts")

# 小 eps DBSCAN 分割吨袋 (0.2m)
from sklearn.cluster import DBSCAN
labels = DBSCAN(eps=0.2, min_samples=30, n_jobs=-1).fit_predict(ds)
print(f"\n小 eps 聚类: {labels.max()+1} 个")

bags = []
for lb in range(labels.max()+1):
    m = labels == lb
    c = ds[m]
    if len(c) < 40:
        continue
    L = c[:,0].max()-c[:,0].min()
    W = c[:,1].max()-c[:,1].min()
    H = c[:,2].max()-c[:,2].min()
    # 吨袋: 0.5-1.8m 维度, 体积合理
    dims = sorted([L,W,H])
    if dims[2] < 2.0 and dims[0] > 0.4:
        bags.append({
            "id": f"bag{len(bags)+1}", "pts": len(c),
            "L_cm": round(L*100), "W_cm": round(W*100), "H_cm": round(H*100),
            "cx": round(float(c[:,0].mean()),2), "cy": round(float(c[:,1].mean()),2),
            "zmin": round(float(c[:,2].min()),2), "zmax": round(float(c[:,2].max()),2),
        })

bags.sort(key=lambda b: b["cx"])
print(f"\n=== 精分割结果: {len(bags)} 个吨袋 ===")
for b in bags:
    print(f"  {b['id']}: {b['L_cm']}x{b['W_cm']}x{b['H_cm']}cm @({b['cx']},{b['cy']}) z:{b['zmin']:.2f}-{b['zmax']:.2f} pts={b['pts']}")

with open(os.path.join(OUT, "bigbags_refined.json"), "w", encoding="utf-8") as f:
    json.dump({"n": len(bags), "bags": bags}, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> {os.path.join(OUT, 'bigbags_refined.json')}")
