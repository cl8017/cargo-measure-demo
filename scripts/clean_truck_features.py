# -*- coding: utf-8 -*-
"""clean_truck_features.py — 用干净货车聚类分析特征.
基于 DBSCAN 找到的货车聚类(不框环境), 提炼可复用的识别特征."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

# 货车区 (从 cutout_truck 聚类): x 3.5-16.2, y -2.2-1.5 (绝对坐标)
# 用 DBSCAN 重新聚类, 找"含车头、大而连续"的货车聚类
from sklearn.cluster import DBSCAN
HX, HY = 18.2, -0.3

# 载货车周围候选: 只取 0-4m 高度带 (车+货物)
sel = (np.abs(pts[:,0]-HX) < 20) & (np.abs(pts[:,1]-HY) < 6) & (pts[:,2] > -0.5) & (pts[:,2] < 4)
sub = pts[sel]
comb = (np.floor(sub / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = sub[idx]

labels = DBSCAN(eps=0.5, min_samples=30, n_jobs=-1).fit_predict(ds[:, :2])
best = None
for lb in range(labels.max()+1):
    m = labels == lb
    c = ds[m]
    if len(c) < 3000:
        continue
    if np.min(np.hypot(c[:,0]-HX, c[:,1]-HY)) < 3:
        if best is None or len(c) > len(best):
            best = c

truck = best
print(f"货车聚类: {len(truck):,} pts")
print(f"绝对 bbox: x [{truck[:,0].min():.1f},{truck[:,0].max():.1f}]  "
      f"y [{truck[:,1].min():.1f},{truck[:,1].max():.1f}]  z [{truck[:,2].min():.2f},{truck[:,2].max():.2f}]")

# 转相对车头
rel = truck.copy()
rel[:,0] -= HX
rel[:,1] -= HY
print(f"相对 bbox: x [{rel[:,0].min():.1f},{rel[:,0].max():.1f}]  "
      f"y [{rel[:,1].min():.1f},{rel[:,1].max():.1f}]  z [{rel[:,2].min():.2f},{rel[:,2].max():.2f}]")

# 特征A: 长条比
L = rel[:,0].max()-rel[:,0].min()
W = rel[:,1].max()-rel[:,1].min()
H = rel[:,2].max()-rel[:,2].min()
print(f"\n[特征A] 长条比 L/W = {L:.1f}/{W:.1f} = {L/max(W,0.1):.1f}")

# 特征B: z 分布(货物 vs 车体) - 找 z 主峰
hist, edges = np.histogram(rel[:,2], bins=40, range=(-2,3))
peak = int(np.argmax(hist))
z_peak = (edges[peak]+edges[peak+1])/2
print(f"[特征B] z 主峰 = {z_peak:.2f}m (峰值 {hist[peak]:,}点)")

# 特征C: 车厢底 = z 主峰附近平坦区; 货物 = 主峰之上
z_floor = z_peak + 0.2  # 车厢底之上
cargo = rel[rel[:,2] > z_floor]
body_low = rel[rel[:,2] <= z_floor]
print(f"[特征C] z>主峰+0.2 货物: {len(cargo):,}pts  bbox x[{cargo[:,0].min():.1f},{cargo[:,0].max():.1f}] "
      f"y[{cargo[:,1].min():.1f},{cargo[:,1].max():.1f}] z[{cargo[:,2].min():.2f},{cargo[:,2].max():.2f}]")
print(f"        z<=主峰 车体/底盘: {len(body_low):,}pts")

# 特征D: 车头 vs 车厢 (车头在 x 正方向, 有更高结构)
# 车头 = x 靠近0 且 z 高(驾驶室)
cab_candidate = rel[(rel[:,0] > -2) & (rel[:,2] > 0.5)]
print(f"\n[特征D] 车头候选(x>-2, z>0.5): {len(cab_candidate):,}pts  "
      f"x[{cab_candidate[:,0].min():.1f},{cab_candidate[:,0].max():.1f}] "
      f"z[{cab_candidate[:,2].min():.2f},{cab_candidate[:,2].max():.2f}]")

# 特征E: 两侧车轮/底盘最低点
print(f"\n[特征E] 车体两侧最低 z (底盘/轮):")
ymed = np.median(rel[:,1])
left = rel[rel[:,1] < ymed-0.5]
right = rel[rel[:,1] > ymed+0.5]
print(f"  y中位={ymed:.2f}  左侧最低={left[:,2].min():.2f}  右侧最低={right[:,2].min():.2f}")

# 特征F: 货物区 2D 形状(是不是矩形/长条)
if len(cargo) > 100:
    print(f"\n[特征F] 货物 2D 形态: x 长{L_cargo if False else (cargo[:,0].max()-cargo[:,0].min()):.1f}m, "
          f"y 宽{cargo[:,1].max()-cargo[:,1].min():.1f}m")

# 保存干净特征
feat = {
    "truck_bbox_rel": [rel[:,0].min(), rel[:,0].max(), rel[:,1].min(), rel[:,1].max()],
    "L_m": round(L,1), "W_m": round(W,1), "ratio": round(L/max(W,0.1),1),
    "z_peak": round(z_peak,2),
    "z_floor_thresh": round(z_floor,2),
    "cab_hint": [float(cab_candidate[:,0].mean()) if len(cab_candidate) else None,
                 float(cab_candidate[:,2].max()) if len(cab_candidate) else None],
}
with open(rf"{OUT}\clean_truck_features.json","w",encoding="utf-8") as f:
    json.dump(feat, f, ensure_ascii=False, indent=2)
print(f"\n特征 -> {OUT}\\clean_truck_features.json")
