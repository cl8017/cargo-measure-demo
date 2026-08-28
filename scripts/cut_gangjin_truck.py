# -*- coding: utf-8 -*-
"""
cut_gangjin_truck.py — 钢筋场景货车切割 (基于用户确认: 红车头 + 橙黄工字钢)
定位: 工字钢橙黄点 z 主峰 ≈ 车厢底; 货物 = 车厢底上方的橙黄+周边点.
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
print(f"[0] 地面 z = {z_ground:.2f}")

# 1. 找橙色工字钢 (全场景)
orange = (ds_rgb[:,0]>0.4)&(ds_rgb[:,0]>ds_rgb[:,2]*1.8)&(ds_rgb[:,1]>0.2)&(ds_rgb[:,1]<0.7)&(ds[:,2]>z_ground+0.3)&(ds[:,2]<z_ground+3)
op = ds[orange]
print(f"[1] 橙黄工字钢点: {len(op):,}")

# 2. 橙黄点聚类, 找最大的"工字钢堆" (货车上的)
from sklearn.cluster import DBSCAN
from collections import Counter
if len(op) > 100:
    ol = DBSCAN(eps=2.0, min_samples=50, n_jobs=-1).fit_predict(op[:, :2])
    cnt = Counter(ol[ol>=0])
    best_cl = cnt.most_common(1)[0][0]
    cargo_orange = op[ol == best_cl]
    print(f"[2] 最大工字钢堆: {len(cargo_orange):,}点 "
          f"@({cargo_orange[:,0].mean():.1f},{cargo_orange[:,1].mean():.1f})")
    print(f"    bbox: x[{cargo_orange[:,0].min():.1f},{cargo_orange[:,0].max():.1f}] "
          f"y[{cargo_orange[:,1].min():.1f},{cargo_orange[:,1].max():.1f}] "
          f"z[{cargo_orange[:,2].min():.2f},{cargo_orange[:,2].max():.2f}]")
else:
    print("[!] 橙黄点太少")
    exit()

# 3. 车厢底 = 工字钢堆 z 主峰 (底部)
ho, eo = np.histogram(cargo_orange[:,2], bins=20)
pk = int(np.argmax(ho))
z_floor = (eo[pk] + eo[pk+1])/2
print(f"[3] 车厢底 z = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")

# 4. 车厢范围 = 工字钢堆范围 + margin
cx, cy = cargo_orange[:,0].mean(), cargo_orange[:,1].mean()
L = cargo_orange[:,0].max() - cargo_orange[:,0].min()
W = cargo_orange[:,1].max() - cargo_orange[:,1].min()
print(f"[4] 车厢尺寸: {L:.1f} x {W:.1f}m @({cx:.1f},{cy:.1f})")

# 5. 提取车厢内点 (车身 + 货物)
m = 1.0
in_box = ((ds[:,0] > cx - L/2 - m) & (ds[:,0] < cx + L/2 + m)
          & (ds[:,1] > cy - W/2 - m) & (ds[:,1] < cy + W/2 + m))
truck = ds[in_box]
truck_rgb = ds_rgb[in_box]
# 离地 + 剔除高空
truck = truck[(truck[:,2] > z_ground+0.05) & (truck[:,2] < z_ground+5)]
# 车身: 车厢底以下 + 附近
body = truck[truck[:,2] < z_floor + 0.15]
# 货物: 车厢底以上
cargo = truck[truck[:,2] >= z_floor + 0.15]
print(f"[5] 车身{len(body):,} 货物{len(cargo):,}")

cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
       cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
if cb:
    print(f"[6] 货物: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m")

# 红色车头 (车厢一端)
red = (truck_rgb[:,0]>0.45)&(truck_rgb[:,0]>truck_rgb[:,1]*1.5)&(truck_rgb[:,0]>truck_rgb[:,2]*1.5)
head = truck[red]
print(f"[7] 车厢内红点(车头): {len(head):,}")

data = {
    "meta": {
        "scene": "钢筋-货车(工字钢)",
        "z_ground": round(z_ground,2), "z_floor": round(z_floor,2),
        "truck_center": [round(cx,1), round(cy,1)],
        "truck_len": round(L,2), "truck_w": round(W,2),
        "note": "红=车头 蓝=车身 绿=工字钢货物",
    },
    "head": head.tolist(),
    "body": body.tolist(),
    "cargo": cargo.tolist(),
    "cargo_bbox": cb,
}
jpath = os.path.join(OUT, "gangjin_truck.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"\n保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
