# -*- coding: utf-8 -*-
"""cutout_truck_v2.py — 正确分割货车: 车厢底 vs 货物.
基于 z 直方图: 车厢底主峰 -1.5~0.7, 货物 0.7~1.5 (稀疏但存在).
用自适应 z 阈值分割, 车头红/车厢蓝/货物绿."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

HX, HY = 18.2, -0.3  # 车头

# 货车 bbox: x 2-17 (车头右侧 x>17 是驾驶室), y -3.5-3.5
sel = (np.abs(pts[:,0]-HX) < 16) & (np.abs(pts[:,1]-HY) < 3.5) & (pts[:,2] > -2) & (pts[:,2] < 3)
sub = pts[sel]
sub_rgb = rgb[sel]

# 5cm 下采样
comb = (np.floor(sub / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = sub[idx]
ds_rgb = sub_rgb[idx]
print(f"货车区: {len(ds):,} pts (5cm)")

# 车体 = 与车头连通的大聚类
from sklearn.cluster import DBSCAN
labels = DBSCAN(eps=0.5, min_samples=30, n_jobs=-1).fit_predict(ds[:, :2])
truck_label = None
for lb in range(labels.max()+1):
    m = labels == lb
    c = ds[m]
    if len(c) < 3000:
        continue
    if np.min(np.hypot(c[:,0]-HX, c[:,1]-HY)) < 4:
        truck_label = lb
        break
if truck_label is None:
    print("!! 未找到车体")
    exit()
m = labels == truck_label
truck = ds[m]
truck_rgb = ds_rgb[m]
print(f"车体: {len(truck):,}pts, bbox x {truck[:,0].min():.1f}-{truck[:,0].max():.1f} "
      f"y {truck[:,1].min():.1f}-{truck[:,1].max():.1f} z {truck[:,2].min():.2f}-{truck[:,2].max():.2f}")

# 自适应 z 阈值: 车体主峰 vs 货物
# 车厢底 z 主峰 (取 z 直方图最大 bin)
hist, edges = np.histogram(truck[:, 2], bins=30)
peak_bin = int(np.argmax(hist))
body_z_center = (edges[peak_bin] + edges[peak_bin+1]) / 2
print(f"车体 z 主峰: {body_z_center:.2f}m")

# 货物 = z > 主峰 + 0.3 (车厢底之上)
z_thresh = body_z_center + 0.3
is_cargo = truck[:, 2] > z_thresh
cargo = truck[is_cargo]
body_pts = truck[~is_cargo]
print(f"z阈值 {z_thresh:.2f}: 车体 {len(body_pts):,} 货物 {len(cargo):,}")

# 货物分块: 1m 网格
cargo_blocks = []
if len(cargo):
    cell = 1.0
    cx0, cy0 = cargo[:, 0].min(), cargo[:, 1].min()
    gx = np.floor((cargo[:,0]-cx0)/cell).astype(int)
    gy = np.floor((cargo[:,1]-cy0)/cell).astype(int)
    from collections import defaultdict
    groups = defaultdict(list)
    for i in range(len(cargo)):
        groups[(gx[i], gy[i])].append(i)
    print(f"货物网格块: {len(groups)} 个")
    for (kx, ky), idxs in sorted(groups.items()):
        c = cargo[idxs]
        if len(c) < 15:
            continue
        L = c[:,0].max()-c[:,0].min()
        W = c[:,1].max()-c[:,1].min()
        H = c[:,2].max()-c[:,2].min()
        cargo_blocks.append({
            "id": f"cargo{len(cargo_blocks)+1}",
            "dims_cm": [round(L*100), round(W*100), round(H*100)],
            "center": [round(float(c[:,0].mean()),2), round(float(c[:,1].mean()),2)],
            "z0": round(float(c[:,2].min()),2),
            "pts": c.tolist(),
        })
        print(f"  块{len(cargo_blocks)}: {L:.1f}x{W:.1f}x{H:.1f}m @({c[:,0].mean():.1f},{c[:,1].mean():.1f})")

# 车头 = 红色点集中区 (x>15)
is_cab = body_pts[:, 0] > (HX - 1.5)
cab = body_pts[is_cab]
body2 = body_pts[~is_cab]
print(f"\n车头(x>16.7): {len(cab):,}  车厢: {len(body2):,}")

# 环境 (排除车体)
env_sel = (np.abs(pts[:,0]-HX) < 40) & (np.abs(pts[:,1]-HY) < 20) & (pts[:,2] > -1.5) & (pts[:,2] < 3)
env = pts[env_sel]
in_truck = (np.abs(env[:,0]-HX) < 16) & (np.abs(env[:,1]-HY) < 3.5)
env = env[~in_truck]
if len(env) > 30000:
    rng = np.random.RandomState(7)
    env = env[rng.choice(len(env), 30000, replace=False)]
print(f"环境(抽稀): {len(env):,}")

# 输出
def rel(a):
    return [[float(p[0]-HX), float(p[1]-HY), float(p[2])] for p in a]

data = {
    "meta": {
        "scene": "载货车-最终v2",
        "truck_head": [HX, HY],
        "z_thresh": round(z_thresh, 2),
        "note": "红=车头 蓝=车厢 绿=货物块(1m网格) 灰=环境",
        "n_blocks": len(cargo_blocks),
    },
    "cab": rel(cab),
    "body": rel(body2),
    "cargo_blocks": [{"id": b["id"], "dims_cm": b["dims_cm"], "pts": rel(b["pts"])} for b in cargo_blocks],
    "env": rel(env),
}
jpath = os.path.join(OUT, "truck_final.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"\n输出 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
