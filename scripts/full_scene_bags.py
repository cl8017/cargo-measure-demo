# -*- coding: utf-8 -*-
"""full_scene_bags.py — 全场景 0-3m 高度带的所有"立方体"物体扫描.
目标: 找出全场景里所有 ~1m³ 的独立物体(吨袋), 看总数是否~20."""
import numpy as np
import laspy
import json, os

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])

# 0.3-3m 高度带 (吨袋带), 5cm 下采样
sel = (pts[:, 2] > 0.3) & (pts[:, 2] < 3.0)
sub = pts[sel]
comb = (np.floor(sub / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = sub[idx]
print(f"0.3-3m 带 5cm下采样: {len(ds):,} pts")

# 小 eps 聚类 (0.2m) 分割个体
from sklearn.cluster import DBSCAN
labels = DBSCAN(eps=0.2, min_samples=25, n_jobs=-1).fit_predict(ds)
print(f"聚类: {labels.max()+1} 个")

bags = []
for lb in range(labels.max()+1):
    m = labels == lb
    c = ds[m]
    if len(c) < 30:
        continue
    L = c[:,0].max()-c[:,0].min()
    W = c[:,1].max()-c[:,1].min()
    H = c[:,2].max()-c[:,2].min()
    dims = sorted([L,W,H])
    # 立方体形态: 0.5-1.8m, 长宽比 < 2
    if dims[2] < 1.8 and dims[0] > 0.4 and dims[2]/max(dims[0],0.1) < 2.0:
        bags.append({
            "cluster": lb, "pts": len(c),
            "L_cm": round(L*100), "W_cm": round(W*100), "H_cm": round(H*100),
            "cx": round(float(c[:,0].mean()),2), "cy": round(float(c[:,1].mean()),2),
            "zmin": round(float(c[:,2].min()),2),
        })

bags.sort(key=lambda b: (b["zmin"], b["cx"], b["cy"]))
print(f"\n全场景立方体物体(吨袋候选): {len(bags)} 个")
for b in bags:
    print(f"  {b['cluster']:<4} {b['L_cm']}x{b['W_cm']}x{b['H_cm']}cm @({b['cx']:6.1f},{b['cy']:6.1f}) z:{b['zmin']:.2f} pts={b['pts']}")

# 按 zmin 分组看是不是"堆叠层"
print("\n按 zmin 分段:")
from collections import Counter
zs = Counter(round(b["zmin"]) for b in bags)
for zk in sorted(zs):
    print(f"  z≈{zk}m: {zs[zk]} 个")

with open(os.path.join(OUT, "full_bags.json"), "w", encoding="utf-8") as f:
    json.dump({"n": len(bags), "bags": bags}, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> {os.path.join(OUT, 'full_bags.json')}")
