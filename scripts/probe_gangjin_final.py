# -*- coding: utf-8 -*-
"""cut_gangjin_final7.py — 钢筋货车最终精确切割 (v7).
基于决定性分析:
  x 11-13 段高层点 y 分布广(-1~6.5) = 车厢前部/凹陷边缘(非货物)
  x 13-15 段高层点 y 集中(0~3.5) = 真正货物
  货物起点 x≈13, y 0~3.5
同时验证 x 后续边界.
"""
import numpy as np
import laspy
import json, os

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
comb = (np.floor(pts/0.05).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]; ds_rgb = rgb[idx]
hist, edges = np.histogram(ds[:,2], bins=60)
z_ground = (edges[np.argmax(hist)]+edges[np.argmax(hist)+1])/2
print(f"地面={z_ground:.2f}")

# 先精确探测货物沿 x 的边界: 用"高层点 y 集中度"扫描
print("=== 货物边界扫描 (每 0.5m: 高层点 + y集中度) ===")
cargo_bounds = []
for xs in np.arange(10, 27, 0.5):
    hi = ds[(ds[:,0]>xs)&(ds[:,0]<xs+0.5)&(ds[:,1]>-1)&(ds[:,1]<6.5)&(ds[:,2]>z_ground+0.7)]
    if len(hi) < 50:
        continue
    # y 中位 + y 范围(去掉极端)
    ymed = np.median(hi[:,1])
    ylo, yhi = np.percentile(hi[:,1], [10, 90])
    print(f"  x[{xs:5.1f},{xs+0.5:5.1f}]: 高层{len(hi):>5,}  y中位={ymed:4.1f} y10-90=[{ylo:4.1f},{yhi:4.1f}]")
