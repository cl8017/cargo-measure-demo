# -*- coding: utf-8 -*-
"""detect_bigbags.py — 检测吨袋: 全场景离地点小 eps 聚类, 筛选 0.6-1.4m 立方体形态.
吨袋(Big Bag): ~1m 见方 × ~1m 高. 找到所有吨袋, 统计数量与位置.
输出: 吨袋聚类 + 3D 坐标 + 可视化."""
import numpy as np
import laspy
import json, os

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])

# 10cm 下采样
comb = (np.floor(pts / 0.10).astype(np.int64) * np.array([10000000, 10000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]
print(f"下采样10cm: {len(ds):,} pts")

# 地面剔除 (z < 0.5 是地面, 但注意这里 z 是绝对坐标)
off = ds[ds[:, 2] >= 0.5]
print(f"离地: {len(off):,} pts")

# 小 eps 聚类 (0.3m) 找个体物体
from sklearn.cluster import DBSCAN
# 全量太慢, 抽样 + 但吨袋要全
# 直接全量 DBSCAN eps=0.3 可能太慢, 用分批策略: 先粗再精
labels = DBSCAN(eps=0.3, min_samples=15, n_jobs=-1).fit_predict(off)

# 筛选吨袋: 0.6-1.5m 立方体形态
bigbags = []
for lb in range(labels.max() + 1):
    m = labels == lb
    c = off[m]
    if len(c) < 20:
        continue
    L = c[:, 0].max() - c[:, 0].min()
    W = c[:, 1].max() - c[:, 1].min()
    H = c[:, 2].max() - c[:, 2].min()
    # 立方体形态: 三个维度都在 0.5-1.6m, 且体积合理
    dims = sorted([L, W, H])
    # 吨袋: 最大维 < 1.8, 最小维 > 0.4, 长宽比 < 2
    if dims[2] < 1.8 and dims[0] > 0.4 and (dims[2] / max(dims[0], 0.1)) < 2.2:
        bigbags.append({
            "cluster": lb, "pts": len(c),
            "L": round(L, 2), "W": round(W, 2), "H": round(H, 2),
            "cx": round(float(c[:, 0].mean()), 2),
            "cy": round(float(c[:, 1].mean()), 2),
            "cz": round(float(c[:, 2].mean()), 2),
            "zmin": round(float(c[:, 2].min()), 2),
            "zmax": round(float(c[:, 2].max()), 2),
        })

bigbags.sort(key=lambda b: (b["zmin"], b["cx"]))
print(f"\n检测到吨袋候选: {len(bigbags)} 个")
for b in bigbags:
    print(f"  #{b['cluster']:<3} pts={b['pts']:>5}  {b['L']:.2f}x{b['W']:.2f}x{b['H']:.2f} m  "
          f"@({b['cx']:.1f},{b['cy']:.1f}) z:{b['zmin']:.2f}-{b['zmax']:.2f}")

# 吨袋位置聚类 -> 找"车"(吨袋聚集区)
if bigbags:
    bpts = np.array([[b["cx"], b["cy"]] for b in bigbags])
    from sklearn.cluster import DBSCAN as DB2
    blabels = DB2(eps=2.0, min_samples=3).fit_predict(bpts)
    print(f"\n吨袋分组(车): {blabels.max()+1} 组")
    for g in range(blabels.max()+1):
        gb = [bigbags[i] for i in range(len(bigbags)) if blabels[i] == g]
        if not gb:
            continue
        xs = [b["cx"] for b in gb]; ys = [b["cy"] for b in gb]
        print(f"  组{g}: {len(gb)} 个吨袋  x:{min(xs):.1f}-{max(xs):.1f} y:{min(ys):.1f}-{max(ys):.1f}")

# 保存
with open(os.path.join(OUT, "bigbags.json"), "w", encoding="utf-8") as f:
    json.dump({"n": len(bigbags), "bigbags": bigbags}, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> {os.path.join(OUT, 'bigbags.json')}")
