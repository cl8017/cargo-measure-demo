# -*- coding: utf-8 -*-
"""understand_target.py — 彻底理解目标货车结构 (不猜, 直接看数据).
红色车头(18,-0.3), 分析其周围 ±15m, z 0-4m 的完整结构."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

# 车头 (18.6, 0.6), 分析 ±16m 范围, z -2 ~ 4
HX, HY = 18.6, 0.6
area = pts[(np.abs(pts[:,0]-HX)<16) & (np.abs(pts[:,1]-HY)<10) & (pts[:,2]>-2) & (pts[:,2]<4)]
area_rgb = rgb[(np.abs(pts[:,0]-HX)<16) & (np.abs(pts[:,1]-HY)<10) & (pts[:,2]>-2) & (pts[:,2]<4)]
print(f"车头周围区域: {len(area):,} pts")

# 0.1m 下采样
comb = (np.floor(area/0.1).astype(np.int64)*np.array([10000000,10000,1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = area[idx]
ds_rgb = area_rgb[idx]
print(f"0.1m 下采样: {len(ds):,}")

# ============ 1. 地面 ============
hist, edges = np.histogram(ds[:,2], bins=40, range=(-2,4))
z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2
print(f"\n[地面] z = {z_ground:.2f}")

# ============ 2. 离地物体 3D 分布 ============
off = ds[ds[:,2] > z_ground + 0.3]
off_rgb = ds_rgb[ds[:,2] > z_ground + 0.3]
print(f"[离地] {len(off):,} pts, z[{off[:,2].min():.2f},{off[:,2].max():.2f}]")

# 红色点(车头)
red = (off_rgb[:,0]>0.5)&(off_rgb[:,0]>off_rgb[:,1]*1.4)&(off_rgb[:,0]>off_rgb[:,2]*1.4)
rp = off[red]
print(f"[车头红点] {len(rp):,} 中心({rp[:,0].mean():.1f},{rp[:,1].mean():.1f}) "
      f"x[{rp[:,0].min():.1f},{rp[:,0].max():.1f}] y[{rp[:,1].min():.1f},{rp[:,1].max():.1f}] z[{rp[:,2].min():.2f},{rp[:,2].max():.2f}]")

# ============ 3. 离地物体沿 x 分布 (看车头→车厢结构) ============
print(f"\n[离地物体沿x分布] (每2m, z 0-4):")
for xs in range(int(off[:,0].min()//2*2), int(off[:,0].max())+2, 2):
    seg = off[(off[:,0]>xs)&(off[:,0]<xs+2)]
    if len(seg) < 100:
        continue
    print(f"  x {xs}-{xs+2}: {len(seg):>6,}  z[{seg[:,2].min():.2f},{seg[:,2].max():.2f}]  "
          f"y[{seg[:,1].min():.1f},{seg[:,1].max():.1f}]")

# ============ 4. 离地物体沿 y 分布 ============
print(f"\n[离地物体沿y分布] (每2m):")
for ys in range(int(off[:,1].min()//2*2), int(off[:,1].max())+2, 2):
    seg = off[(off[:,1]>ys)&(off[:,1]<ys+2)]
    if len(seg) < 100:
        continue
    print(f"  y {ys}-{ys+2}: {len(seg):>6,}  z[{seg[:,2].min():.2f},{seg[:,2].max():.2f}]")

# ============ 5. 保存现场数据供可视化 ============
data = {
    "meta": {"scene": "目标货车周围", "head": [HX, HY], "z_ground": round(z_ground,2)},
    "pts": ds.tolist(), "rgb": ds_rgb.tolist(),
}
jpath = os.path.join(OUT, "target_area.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"\n保存现场 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.1f} MB)")
