# -*- coding: utf-8 -*-
"""cut_precise_truck.py — 精确切出目标货车 (x 3-22, y -3~3 窄条带).
基于 understand_target: 货车在 y -3~3, x 4-22 (z 0-2m).
做干净的车身/货物分离, 供用户确认."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
comb = (np.floor(pts / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]
ds_rgb = rgb[idx]

# 货车窄条带: x 3-22, y -3.5~3.5 (从 understand 数据: y -2~2 是货车带)
HX = 18.6  # 车头 x
truck_zone = (ds[:,0] > 3) & (ds[:,0] < 22) & (ds[:,1] > -3.5) & (ds[:,1] < 3.5)
zone = ds[truck_zone]
zone_rgb = ds_rgb[truck_zone]
print(f"货车窄条带 (x 3-22, y -3.5~3.5): {len(zone):,} pts")

# 地面
hist, edges = np.histogram(zone[:,2], bins=40, range=(-2,4))
z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2
print(f"地面 z = {z_ground:.2f}")

# 离地
off = zone[zone[:,2] > z_ground + 0.3]
off_rgb = zone_rgb[zone[:,2] > z_ground + 0.3]
print(f"离地: {len(off):,} pts, z[{off[:,2].min():.2f},{off[:,2].max():.2f}]")

# 关键: 车厢底 = 离地物体 z 主峰
hist2, edges2 = np.histogram(off[:,2], bins=30, range=(z_ground, 4))
pk = int(np.argmax(hist2))
z_floor = (edges2[pk] + edges2[pk+1])/2
print(f"离地次峰(车厢底) = {z_floor:.2f}m (离地 {z_floor-z_ground:.2f})")

# 分离: 货物 = 车厢底 + 0.2 以上, 到 4m
z_sep = z_floor + 0.2
body = off[off[:,2] < z_sep]
cargo = off[off[:,2] >= z_sep]
print(f"车身(<{z_sep:.2f}): {len(body):,}  pts")
print(f"货物(>={z_sep:.2f}): {len(cargo):,}  pts")
if len(cargo):
    print(f"货物 bbox: x[{cargo[:,0].min():.1f},{cargo[:,0].max():.1f}] "
          f"y[{cargo[:,1].min():.1f},{cargo[:,1].max():.1f}] z[{cargo[:,2].min():.2f},{cargo[:,2].max():.2f}]")
    # 货物 2D 密度 (看吨袋排布)
    from collections import Counter
    cell = 0.5
    x0, y0 = cargo[:,0].min(), cargo[:,1].min()
    gx = np.floor((cargo[:,0]-x0)/cell).astype(int)
    gy = np.floor((cargo[:,1]-y0)/cell).astype(int)
    grid = Counter(zip(gx, gy))
    dense = {k:v for k,v in grid.items() if v>30}
    print(f"\n货物 0.5m 高密度格: {len(dense)} 个")
    # 按 y 分排
    yrows = Counter()
    for (gxx, gyy), v in dense.items():
        yrows[gyy] += v
    print("货物按 y 分布:")
    for yy in sorted(yrows):
        print(f"  y≈{y0+yy*cell+0.25:5.2f}: {yrows[yy]:>5} pts")

# 保存干净货车
data = {
    "meta": {
        "scene": "目标货车-精确裁剪",
        "truck_head_x": HX,
        "z_ground": round(z_ground,2), "z_floor": round(z_floor,2),
        "bbox": [3, 22, -3.5, 3.5],
        "note": "红=车头 蓝=车身 绿=货物",
    },
    "body": (body - [HX, 0, 0]).tolist(),
    "cargo": (cargo - [HX, 0, 0]).tolist(),
}
jpath = os.path.join(OUT, "precise_truck.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"\n保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
