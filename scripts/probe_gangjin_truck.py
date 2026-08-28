# -*- coding: utf-8 -*-
"""probe_gangjin_truck.py — 探明钢筋场景中真正的"拉钢筋货车".
用 区域车厢底 + 货物矮(1-2m) + 下方悬空 判别."""
import numpy as np
import laspy

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
comb = (np.floor(pts/0.05).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]
ds_rgb = rgb[idx]
hist, edges = np.histogram(ds[:,2], bins=60)
z_ground = (edges[np.argmax(hist)]+edges[np.argmax(hist)+1])/2
print(f"钢筋场景 地面={z_ground:.2f}")

# 候选(来自 v6): 货物矮的可能货车
cands = [
    ("truck3", -2.3, -36.2, 8.5, 2.5),
    ("truck2", -2.3, -7.0, 9.5, 2.0),
    ("truck1", -11.6, 16.6, 11.0, 3.5),
]

for name, cx, cy, L, W in cands:
    print(f"\n=== {name} @({cx},{cy}) L={L} W={W} ===")
    in_area = (np.abs(ds[:,0]-cx)<L/2+1) & (np.abs(ds[:,1]-cy)<W/2+1)
    area = ds[in_area]
    area_rgb = ds_rgb[in_area]
    print(f"区域内点: {len(area):,}  z[{area[:,2].min():.1f},{area[:,2].max():.1f}]")
    # z 直方图
    hist2, e2 = np.histogram(area[:,2], bins=20, range=(z_ground, z_ground+6))
    print("z 直方图:")
    for h, a, b in zip(hist2, e2[:-1], e2[1:]):
        if h > 200:
            print(f"  z {a:5.2f}-{b:5.2f}: {h:>6,}  {'#'*int(h/800)}")
    # 红点
    red = (area_rgb[:,0]>0.5)&(area_rgb[:,0]>area_rgb[:,1]*1.4)&(area_rgb[:,0]>area_rgb[:,2]*1.4)
    print(f"红点: {red.sum()}")
