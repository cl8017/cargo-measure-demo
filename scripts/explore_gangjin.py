# -*- coding: utf-8 -*-
"""explore_gangjin.py — 理解钢筋场景: 车头(6.7,12.3)周围 + 各候选的真实结构."""
import numpy as np
import laspy
import json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
comb = (np.floor(pts / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]
ds_rgb = rgb[idx]

# 车头 (6.7,12.3) 周围 ±10m
print("=== 车头(6.7,12.3) 周围 ±10m ===")
area = ds[(np.abs(ds[:,0]-6.7)<10) & (np.abs(ds[:,1]-12.3)<10)]
area_rgb = ds_rgb[(np.abs(ds[:,0]-6.7)<10) & (np.abs(ds[:,1]-12.3)<10)]
print(f"点数: {len(area):,}")
print(f"z 范围: {area[:,2].min():.2f} ~ {area[:,2].max():.2f}")
# 红点
red = (area_rgb[:,0]>0.5)&(area_rgb[:,0]>area_rgb[:,1]*1.4)&(area_rgb[:,0]>area_rgb[:,2]*1.4)
print(f"红点: {red.sum():,}")

# z 直方图
hist, edges = np.histogram(area[:,2], bins=30, range=(-2,8))
print("z 直方图:")
for h,e1,e2 in zip(hist,edges[:-1],edges[1:]):
    if h>1000:
        print(f"  z {e1:5.2f}-{e2:5.2f}: {h:>6,}")

# 沿 x 每 2m 分布
print("\n沿 x 每 2m:")
for xs in np.arange(area[:,0].min(), area[:,0].max(), 2.0):
    seg = area[(area[:,0]>xs)&(area[:,0]<xs+2)]
    if len(seg) > 200:
        print(f"  x[{xs:5.1f}]: {len(seg):>6,}  z[{seg[:,2].min():.1f},{seg[:,2].max():.1f}]")
