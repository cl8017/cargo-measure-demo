# -*- coding: utf-8 -*-
"""locate_by_color.py — 用颜色定位货车 (红色车头 + 橙黄工字钢).
用户确认: 红色车头, 货物是堆叠的工字钢(橙黄色/锈色).
位置: 候选1(24.6,21.0), 2(30.9,-2.0), 3(10.2,20.5) 中间 → 约(21.9,13.2)
"""
import numpy as np
import laspy

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

print("=== 颜色特征定位 ===\n")

# 1. 红色车头: R 高, G/B 低
red = (rgb[:,0] > 0.45) & (rgb[:,0] > rgb[:,1]*1.5) & (rgb[:,0] > rgb[:,2]*1.5)
rp = pts[red]
print(f"红色点(车头): {len(rp):,}")
if len(rp):
    # 红色点聚类 (找车头簇)
    from sklearn.cluster import DBSCAN
    rl = DBSCAN(eps=1.5, min_samples=100, n_jobs=-1).fit_predict(rp[:, :2])
    from collections import Counter
    cnt = Counter(rl[rl>=0])
    print(f"红色簇: {len(cnt)} 个")
    for cl, n in cnt.most_common(8):
        m = rl == cl
        c = rp[m]
        print(f"  簇{cl}: {n}点 中心({c[:,0].mean():.1f},{c[:,1].mean():.1f}) "
              f"x[{c[:,0].min():.1f},{c[:,0].max():.1f}] y[{c[:,1].min():.1f},{c[:,1].max():.1f}]")

# 2. 橙黄工字钢: R 高, G 中, B 低 (锈色/橙黄)
orange = (rgb[:,0] > 0.4) & (rgb[:,0] > rgb[:,2]*2.0) & (rgb[:,1] > 0.15) & (rgb[:,1] < 0.75) & (rgb[:,0] > 0.2)
op = pts[orange]
print(f"\n橙黄点(工字钢): {len(op):,}")
if len(op):
    from sklearn.cluster import DBSCAN
    ol = DBSCAN(eps=2.0, min_samples=200, n_jobs=-1).fit_predict(op[:, :2])
    from collections import Counter
    cnt2 = Counter(ol[ol>=0])
    print(f"橙黄簇: {len(cnt2)} 个")
    for cl, n in cnt2.most_common(10):
        m = ol == cl
        c = op[m]
        print(f"  簇{cl}: {n}点 中心({c[:,0].mean():.1f},{c[:,1].mean():.1f}) "
              f"x[{c[:,0].min():.1f},{c[:,0].max():.1f}] y[{c[:,1].min():.1f},{c[:,1].max():.1f}]")
