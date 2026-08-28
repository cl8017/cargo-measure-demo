# -*- coding: utf-8 -*-
"""cutout_truck.py — 剪出完整载货车(车头+车厢+货物), 分开着色.
车头: (18.2, -0.3) 红色. 车厢往 x 负方向延伸. 
策略: 用"车体是连片密集区"做区域生长/凸包, 裁剪出车+货, 排除环境."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

# 车头锚点
HX, HY = 18.2, -0.3

# 在车头周围 ±35m, 0.1-4m 带取点
sel = (np.abs(pts[:, 0]-HX) < 35) & (np.abs(pts[:, 1]-HY) < 12) & (pts[:, 2] > 0.1) & (pts[:, 2] < 4.0)
sub = pts[sel]
sub_rgb = rgb[sel]

# 5cm 下采样
comb = (np.floor(sub / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = sub[idx]
ds_rgb = sub_rgb[idx]
print(f"车头周围候选: {len(ds):,} pts (5cm)")

# 用 DBSCAN 聚类找"车体" (车是一个大而连续的点集)
from sklearn.cluster import DBSCAN
labels = DBSCAN(eps=0.6, min_samples=50, n_jobs=-1).fit_predict(ds[:, :2])

# 找包含车头的聚类 = 车体
truck_label = None
for lb in range(labels.max()+1):
    m = labels == lb
    c = ds[m]
    if len(c) < 5000:
        continue
    # 聚类中心距离车头近, 或包含车头点
    dmin = np.min(np.hypot(c[:, 0]-HX, c[:, 1]-HY))
    if dmin < 3:
        truck_label = lb
        print(f"聚类[{lb}]: {len(c):,}pts, 距车头最近 {dmin:.1f}m  ← 车体")
        break

if truck_label is None:
    print("!! 未找到含车头的聚类")
else:
    m = labels == truck_label
    truck = ds[m]
    truck_rgb = ds_rgb[m]
    print(f"\n车体范围: x {truck[:,0].min():.1f}-{truck[:,0].max():.1f}  y {truck[:,1].min():.1f}-{truck[:,1].max():.1f}")
    print(f"z: {truck[:,2].min():.2f}-{truck[:,2].max():.2f}")

    # 区分 车头/车厢/货物:
    # 车头 = 红色点附近 (x>15)
    # 车厢 = x 4-15
    # 货物 = 车厢上方 z>0.5 的凸起
    # 按 z 和 x 分
    is_cab = truck[:, 0] > 15.0
    cab = truck[is_cab]
    cab_c = truck_rgb[is_cab]
    body = truck[~is_cab]
    body_c = truck_rgb[~is_cab]
    print(f"\n车头区(x>15): {len(cab):,}pts  车厢区(x<=15): {len(body):,}pts")

    # 车厢内: 低层(车厢底, z<0.6) vs 货物(z>=0.6)
    cargo_mask = body[:, 2] >= 0.6
    floor = body[~cargo_mask]
    cargo = body[cargo_mask]
    print(f"车厢底: {len(floor):,}pts  货物: {len(cargo):,}pts")

    # 保存分类
    data = {
        "meta": {
            "scene": "载货车",
            "truck_head": [HX, HY],
            "bbox": [truck[:,0].min(), truck[:,0].max(), truck[:,1].min(), truck[:,1].max()],
            "note": "红=车头 蓝=车厢 绿=货物",
        },
        "cab": (cab[:, :3] - [HX, HY, 0]).tolist(),
        "cab_rgb": cab_c.tolist(),
        "body": (body[:, :3] - [HX, HY, 0]).tolist(),
        "body_rgb": body_c.tolist(),
        "cargo": (cargo[:, :3] - [HX, HY, 0]).tolist(),
        "cargo_rgb": body_c[cargo_mask].tolist(),
    }

    jpath = os.path.join(OUT, "truck_cutout.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"\n保存 -> {jpath}")
