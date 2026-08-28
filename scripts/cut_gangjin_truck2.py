# -*- coding: utf-8 -*-
"""cut_gangjin_truck2.py — 钢筋货车精确切割 (基于颜色定位 @6.7,12.3).
红车头 @(5.8,12.1), 工字钢 @(6.7,12.3) 16.5x4.6m.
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

# 货车区: 工字钢堆 (6.7,12.3) 16.5x4.6
cx, cy = 6.7, 12.3
L, W = 16.5, 4.6
m = 1.2
in_box = ((ds[:,0] > cx - L/2 - m) & (ds[:,0] < cx + L/2 + m)
          & (ds[:,1] > cy - W/2 - m) & (ds[:,1] < cy + W/2 + m))
truck = ds[in_box]
truck_rgb = ds_rgb[in_box]
print(f"[1] 货车区: {len(truck):,} pts")

# 剔地面 + 高空
keep = (truck[:,2] > z_ground+0.05) & (truck[:,2] < z_ground+5)
truck = truck[keep]; truck_rgb = truck_rgb[keep]
print(f"[2] 剔地面高空: {len(truck):,}")

# 车厢底 = 工字钢橙黄点 z 主峰
orange = (truck_rgb[:,0]>0.4)&(truck_rgb[:,0]>truck_rgb[:,2]*1.8)&(truck_rgb[:,1]>0.2)&(truck_rgb[:,1]<0.7)
op = truck[orange]
print(f"[3] 工字钢点: {len(op):,}")
if len(op):
    ho, eo = np.histogram(op[:,2], bins=20)
    pk = int(np.argmax(ho))
    z_floor = (eo[pk]+eo[pk+1])/2
    print(f"    工字钢 z 主峰(车厢底) = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")

    # 货物 = 车厢底以上
    cargo = truck[truck[:,2] >= z_floor + 0.05]
    body = truck[truck[:,2] < z_floor + 0.15]
    print(f"[4] 车身{len(body):,} 货物{len(cargo):,}")

    # 货物限高 (工字钢堆叠 1-2m)
    cargo_lo = cargo[cargo[:,2] < z_floor + 3]
    cb = ([cargo_lo[:,0].min(), cargo_lo[:,0].max(), cargo_lo[:,1].min(), cargo_lo[:,1].max(),
           cargo_lo[:,2].min(), cargo_lo[:,2].max()] if len(cargo_lo) else None)
    if cb:
        print(f"[5] 货物: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m  n={len(cargo_lo):,}")

    # 红车头
    red = (truck_rgb[:,0]>0.45)&(truck_rgb[:,0]>truck_rgb[:,1]*1.5)&(truck_rgb[:,0]>truck_rgb[:,2]*1.5)
    head = truck[red]
    print(f"[6] 红车头点: {len(head):,}")
    if len(head):
        print(f"    @({head[:,0].mean():.1f},{head[:,1].mean():.1f}) "
              f"x[{head[:,0].min():.1f},{head[:,0].max():.1f}] y[{head[:,1].min():.1f},{head[:,1].max():.1f}]")

    data = {
        "meta": {
            "scene": "钢筋-货车(工字钢)",
            "z_ground": round(z_ground,2), "z_floor": round(z_floor,2),
            "truck_center": [cx, cy],
            "note": "红=车头 蓝=车身 绿=工字钢货物",
        },
        "head": head.tolist(),
        "body": body.tolist(),
        "cargo": cargo_lo.tolist(),
        "cargo_bbox": cb,
    }
    jpath = os.path.join(OUT, "gangjin_truck2.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"\n保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
else:
    print("[!] 区域内无工字钢点")
