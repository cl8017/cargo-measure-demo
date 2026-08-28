# -*- coding: utf-8 -*-
"""cut_gangjin_final3.py — 钢筋货车最终切割 (用户定位: 车厢@14.9,1.4, 车头红@x9-11).
货车: 车厢 x 8~22, y -1.5~5. 工字钢货物堆在 x 8~12 (高z). 车头红在 x 9-11.
"""
import numpy as np
import laspy
import json, os
from collections import Counter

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

# 货车区: 车厢 x 8-22, y -1.5~5 (用户: 候选2=车厢)
x0, x1, y0, y1 = 8, 22, -1.5, 5
in_box = (ds[:,0]>x0) & (ds[:,0]<x1) & (ds[:,1]>y0) & (ds[:,1]<y1)
truck = ds[in_box]; truck_rgb = ds_rgb[in_box]
keep = (truck[:,2] > z_ground+0.05) & (truck[:,2] < z_ground+3.5)
truck = truck[keep]; truck_rgb = truck_rgb[keep]
print(f"[1] 货车区: {len(truck):,} pts")

# 车厢底: 区域 z 主峰 (离地 0.4-1.5m)
low = truck[(truck[:,2] > z_ground+0.4) & (truck[:,2] < z_ground+1.5)]
lh, le = np.histogram(low[:,2], bins=15)
z_floor = (le[np.argmax(lh)] + le[np.argmax(lh)+1])/2
print(f"[2] 车厢底 z = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")

# 货物 = 车厢底以上 (x 8-12 是工字钢堆)
cargo = truck[(truck[:,2] >= z_floor + 0.1) & (truck[:,2] < z_ground + 3.5)]
# 剔除红点(车头)
cargo_rgb = truck_rgb[(truck[:,2] >= z_floor + 0.1) & (truck[:,2] < z_ground + 3.5)]
cargo_red = (cargo_rgb[:,0]>0.45)&(cargo_rgb[:,0]>cargo_rgb[:,1]*1.5)&(cargo_rgb[:,0]>cargo_rgb[:,2]*1.5)
cargo = cargo[~cargo_red]
print(f"[3] 货物(剔红): {len(cargo):,}")

# 货物 bbox
if len(cargo):
    cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
           cargo[:,2].min(), cargo[:,2].max()])
    print(f"[4] 货物: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m")
    print(f"    位置 x[{cb[0]:.1f},{cb[1]:.1f}] y[{cb[2]:.1f},{cb[3]:.1f}]")

# 车身
body = truck[(truck[:,2] > z_ground+0.1) & (truck[:,2] < z_floor+0.35)]
body_rgb = truck_rgb[(truck[:,2] > z_ground+0.1) & (truck[:,2] < z_floor+0.35)]
body_red = (body_rgb[:,0]>0.45)&(body_rgb[:,0]>body_rgb[:,1]*1.5)&(body_rgb[:,0]>body_rgb[:,2]*1.5)
body = body[~body_red]
print(f"[5] 车身: {len(body):,}")

# 红车头
head = truck[(truck_rgb[:,0]>0.45)&(truck_rgb[:,0]>truck_rgb[:,1]*1.5)&(truck_rgb[:,0]>truck_rgb[:,2]*1.5)]
print(f"[6] 红车头: {len(head):,} x[{head[:,0].min():.1f},{head[:,0].max():.1f}]" if len(head) else "[6] 无红点")

# 车头端剔除: 货物 x 8-12, 车头在 x 9-11 附近? 需确认
# 若车头在货物中, 用"货物内红点剔除"已处理. 货物 bbox 若含车头段, 需再截
# 看货物里是否有红点残留
print(f"\n货物内红点残留: {len(cargo[~cargo_red])} (应全剔)")

# 保存
data = {
    "meta": {"scene": "钢筋-货车(最终)", "z_ground": round(z_ground,2),
             "z_floor": round(z_floor,2), "truck_box": [x0,x1,y0,y1],
             "note": "红=车头 蓝=车身 绿=工字钢货物"},
    "head": head.tolist(), "body": body.tolist(), "cargo": cargo.tolist(),
    "cargo_bbox": [round(x,2) for x in cb] if len(cargo) else None,
}
jpath = os.path.join(OUT, "gangjin_final3.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"\n保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
