# -*- coding: utf-8 -*-
"""final_target_truck.py — 精确提取目标货车 (用户确认: 车头(18.6,0.6), 车厢沿x从18→4).
策略:
  1. 车头 = 红色点聚类中心
  2. 车厢 = 从车头沿 x 负方向延伸的长条 (x 4~18, y 车头y±2.5)
  3. 货物 = 车厢底(z≈-0.6)上方 0.2~3m 的点
  4. 干净分离: 车身(蓝) + 货物(绿) + 车头(红)
  5. 输出 3D 查看器 + JSON
"""
import numpy as np
import laspy
import os, json
from collections import Counter

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
comb = (np.floor(pts / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]
ds_rgb = rgb[idx]
print(f"[0] 下采样: {len(ds):,}")

# 地面
hist, edges = np.histogram(ds[:, 2], bins=60)
z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2
print(f"[1] 地面 z = {z_ground:.2f}")

# ===== 车头定位 (红色点, 0.5-3m 带) =====
low = (ds[:,2] > z_ground + 0.3) & (ds[:,2] < z_ground + 4)
red = (ds_rgb[:,0] > 0.5) & (ds_rgb[:,0] > ds_rgb[:,1]*1.4) & (ds_rgb[:,0] > ds_rgb[:,2]*1.4) & low
red_pts = ds[red]
print(f"[2] 红点: {len(red_pts):,}")

# 红点聚类取最大簇 (车头)
from sklearn.cluster import DBSCAN
if len(red_pts) > 100:
    rl = DBSCAN(eps=1.0, min_samples=15).fit_predict(red_pts[:, :2])
    cnt = Counter(rl[rl>=0])
    best = cnt.most_common(1)[0][0] if cnt else -1
    head = red_pts[rl == best] if best >= 0 else red_pts
else:
    head = red_pts
HX, HY = head[:,0].mean(), head[:,1].mean()
print(f"[3] 车头中心: ({HX:.1f}, {HY:.1f})  红点{len(head)}")
print(f"    车头范围: x[{head[:,0].min():.1f},{head[:,0].max():.1f}] "
      f"y[{head[:,1].min():.1f},{head[:,1].max():.1f}] z[{head[:,2].min():.2f},{head[:,2].max():.2f}]")

# ===== 车厢 = 从车头沿 x 负方向 (用户确认) =====
# 车头 x ≈ 18, 车厢 x 4~18. 车厢宽度 = 车头 y ± 2 (窄条)
cab_w = max(head[:,1].max() - head[:,1].min(), 2.0)  # 车头宽
half_w = cab_w / 2 + 0.8
print(f"[4] 车厢 y 范围: {HY-half_w:.1f} ~ {HY+half_w:.1f}")

# 车厢 x 范围: 从车头往 x 负方向到 x=4 (或更精确: 车头左端 ~ 车头x - 14)
x_left = HX - 15.0  # 车厢起点 (车头左约15m)
x_right = HX + 1.0  # 车头右端
print(f"    车厢 x 范围: {x_left:.1f} ~ {x_right:.1f}")

# 提取车厢带内离地点
in_truck = ((ds[:,0] > x_left) & (ds[:,0] < x_right)
            & (np.abs(ds[:,1] - HY) < half_w))
truck = ds[in_truck]
truck_rgb = ds_rgb[in_truck]
print(f"[5] 车厢带内点: {len(truck):,}")

# 剔除高空 (z < z_ground + 5)
hi_mask = truck[:,2] < z_ground + 5
truck = truck[hi_mask]
truck_rgb = truck_rgb[hi_mask]
print(f"    剔除高空后: {len(truck):,}")

# ===== 车厢底 (离地次峰) =====
off = truck[truck[:,2] > z_ground + 0.3]
hist2, edges2 = np.histogram(off[:,2], bins=30, range=(z_ground, z_ground+4))
pk = int(np.argmax(hist2))
z_floor = (edges2[pk] + edges2[pk+1])/2
print(f"[6] 车厢底 z = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")

# ===== 分离: 车身 vs 货物 =====
z_sep = z_floor + 0.2
body = truck[truck[:,2] < z_sep]
cargo = truck[truck[:,2] >= z_sep]
# 货物上限: 车厢底 + 4m
cargo = cargo[cargo[:,2] < z_floor + 4]
print(f"[7] 车身(<{z_sep:.2f}): {len(body):,}")
print(f"    货物(>= {z_sep:.2f}): {len(cargo):,}")
if len(cargo):
    print(f"    货物 bbox: x[{cargo[:,0].min():.1f},{cargo[:,0].max():.1f}] "
          f"y[{cargo[:,1].min():.1f},{cargo[:,1].max():.1f}] z[{cargo[:,2].min():.2f},{cargo[:,2].max():.2f}]")

# ===== 车头点(仅红色, 已在上方 head) =====

# ===== 输出 =====
data = {
    "meta": {
        "scene": "目标货车-最终",
        "head": [round(HX,1), round(HY,1)],
        "z_ground": round(z_ground,2), "z_floor": round(z_floor,2),
        "bbox_x": [round(x_left,1), round(x_right,1)],
        "bbox_y": [round(HY-half_w,1), round(HY+half_w,1)],
        "note": "红=车头 蓝=车身 绿=货物",
    },
    "head": (head - [HX, HY, 0]).tolist(),
    "body": (body - [HX, HY, 0]).tolist(),
    "cargo": (cargo - [HX, HY, 0]).tolist(),
    "cargo_bbox": ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
                    cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None),
}
jpath = os.path.join(OUT, "target_truck_final.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"\n保存 -> {jpath}")
print(f"    大小: {os.path.getsize(jpath)/1024/1024:.2f} MB")
