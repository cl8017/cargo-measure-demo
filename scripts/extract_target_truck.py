# -*- coding: utf-8 -*-
"""extract_target_truck.py — 精确提取目标货车 (红色车头锚定法, 最终版).
基于用户确认: 红色车头 = 货车标志. 车厢在车头后方, 车上载货.
步骤:
  1. 读 colorized las
  2. 找红色点(车头) → 车头中心
  3. 车头周围搜索"车厢+货物"长条
  4. 精确裁剪: 只保留车体高度带内的点 (z: 地面+0.1 ~ 货物顶)
  5. 分离: 车厢底平面以下=车身, 以上=货物
  6. 输出干净的车身+货物点云 + 3D查看器数据
"""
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
print(f"下采样: {len(ds):,} pts")

# 地面
hist, edges = np.histogram(ds[:, 2], bins=60)
z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2
print(f"地面 z = {z_ground:.2f}")

# 1. 红色车头 (0-3m 高度带)
low_mask = (ds[:,2] > z_ground + 0.1) & (ds[:,2] < z_ground + 4)
red = (ds_rgb[:,0] > 0.5) & (ds_rgb[:,0] > ds_rgb[:,1]*1.4) & (ds_rgb[:,0] > ds_rgb[:,2]*1.4) & low_mask
red_pts = ds[red]
print(f"红色车头点: {len(red_pts):,}")

if len(red_pts) < 50:
    print("!! 未找到红色车头")
    exit()

# 红色点聚类找车头(可能在多个位置, 取最大的)
from sklearn.cluster import DBSCAN
if len(red_pts) > 200:
    rl = DBSCAN(eps=1.0, min_samples=20).fit_predict(red_pts[:, :2])
    # 找最大红簇
    from collections import Counter
    cnt = Counter(rl[rl>=0])
    if cnt:
        best_cl = cnt.most_common(1)[0][0]
        head_pts = red_pts[rl == best_cl]
    else:
        head_pts = red_pts
else:
    head_pts = red_pts

HX, HY = head_pts[:,0].mean(), head_pts[:,1].mean()
print(f"车头中心: ({HX:.1f}, {HY:.1f})  点{len(head_pts)}")
print(f"车头范围: x[{head_pts[:,0].min():.1f},{head_pts[:,0].max():.1f}] "
      f"y[{head_pts[:,1].min():.1f},{head_pts[:,1].max():.1f}]")

# 2. 从车头向后搜索车厢+货物: 用 DBSCAN 找与车头相连的大聚类
# 车头周围 ±20m 内, 离地 0-4m 的点
zone_mask = (np.abs(ds[:,0]-HX) < 20) & (np.abs(ds[:,1]-HY) < 8) & (ds[:,2] > z_ground+0.05) & (ds[:,2] < z_ground+5)
zone = ds[zone_mask]
zone_rgb = ds_rgb[zone_mask]
print(f"车头周围区域: {len(zone):,} pts")

# DBSCAN 聚类, 找含车头的聚类
labels = DBSCAN(eps=0.5, min_samples=30, n_jobs=-1).fit_predict(zone[:, :2])
truck_label = None
for lb in range(labels.max()+1):
    m = labels == lb
    c = zone[m]
    if len(c) < 2000:
        continue
    # 聚类中心或最近点到车头
    dmin = np.min(np.hypot(c[:,0]-HX, c[:,1]-HY))
    if dmin < 3:
        if truck_label is None or len(c) > len(zone[labels==truck_label]):
            truck_label = lb

if truck_label is None:
    print("!! 未找到车体聚类")
    exit()

truck = zone[labels == truck_label]
truck_rgb = zone_rgb[labels == truck_label]
print(f"\n车体聚类: {len(truck):,} pts")
print(f"bbox: x[{truck[:,0].min():.1f},{truck[:,0].max():.1f}] "
      f"y[{truck[:,1].min():.1f},{truck[:,1].max():.1f}] z[{truck[:,2].min():.2f},{truck[:,2].max():.2f}]")

# 3. 车体 z 直方图 → 车厢底 + 货物
hist, edges = np.histogram(truck[:,2], bins=40)
peak = int(np.argmax(hist))
z_floor = (edges[peak] + edges[peak+1])/2  # 地面? 不对
# 车体包含地面点, 需要先看 z 分布
print(f"\n车体 z 直方图 (找车厢底次峰):")
# 地面剔除后的 z
gt_mask = truck[:,2] > z_ground + 0.4
truck_off = truck[gt_mask]
hist2, edges2 = np.histogram(truck_off[:,2], bins=30)
pk2 = int(np.argmax(hist2))
z_floor_real = (edges2[pk2] + edges2[pk2+1])/2
print(f"  离地次峰(车厢底) = {z_floor_real:.2f}m (离地 {z_floor_real - z_ground:.2f})")
for h,e1,e2 in zip(hist2,edges2[:-1],edges2[1:]):
    if h > 500:
        print(f"    z {e1:5.2f}-{e2:5.2f}: {h:>5,}")

# 4. 分离: 车身(z<车厢底+0.5) vs 货物(z>车厢底+0.3)
z_sep = z_floor_real + 0.25
body = truck[truck[:,2] < z_sep]
cargo = truck[truck[:,2] >= z_sep]
print(f"\n车身(z<{z_sep:.2f}): {len(body):,} pts")
print(f"货物(z>={z_sep:.2f}): {len(cargo):,} pts")
if len(cargo):
    print(f"货物 bbox: x[{cargo[:,0].min():.1f},{cargo[:,0].max():.1f}] "
          f"y[{cargo[:,1].min():.1f},{cargo[:,1].max():.1f}] z[{cargo[:,2].min():.2f},{cargo[:,2].max():.2f}]")

# 5. 输出
data = {
    "meta": {
        "scene": "载货车-目标货车",
        "truck_head": [round(HX,1), round(HY,1)],
        "z_ground": round(z_ground,2),
        "z_floor": round(z_floor_real,2),
        "note": "红=车头 蓝=车身 绿=货物",
    },
    "head": (head_pts - [HX, HY, 0]).tolist(),
    "body": (body - [HX, HY, 0]).tolist(),
    "cargo": (cargo - [HX, HY, 0]).tolist(),
    "cargo_bbox": ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
                    cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None),
}
jpath = os.path.join(OUT, "target_truck.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"\n保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
