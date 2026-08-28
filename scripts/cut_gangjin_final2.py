# -*- coding: utf-8 -*-
"""cut_gangjin_final2.py — 钢筋货车最终切割 (严格 z 过滤, 排除龙门吊).
工字钢货物: z 0~1.5m, x 5~7.5. 车头红: x 5~7.9. 龙门吊: z 17m (排除).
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

# 货车区: 车头(6.4,-0.6), 只取离地 0~3.5m (排除龙门吊高空)
in_zone = (np.abs(ds[:,0]-6.4) < 6) & (np.abs(ds[:,1]+0.6) < 3.5)
zone = ds[in_zone]; zone_rgb = ds_rgb[in_zone]
keep = (zone[:,2] > z_ground+0.05) & (zone[:,2] < z_ground+3.5)
zone = zone[keep]; zone_rgb = zone_rgb[keep]
print(f"[1] 货车区(离地0-3.5m): {len(zone):,} pts")

# 红车头
red = (zone_rgb[:,0]>0.45)&(zone_rgb[:,0]>zone_rgb[:,1]*1.5)&(zone_rgb[:,0]>zone_rgb[:,2]*1.5)
head = zone[red]
print(f"[2] 红车头: {len(head):,}  x[{head[:,0].min():.1f},{head[:,0].max():.1f}] y[{head[:,1].min():.1f},{head[:,1].max():.1f}] z[{head[:,2].min():.2f},{head[:,2].max():.2f}]")

# 车厢底: 车头区 z 主峰 (车头驾驶室下的底盘)
head_zone = zone[(zone[:,0]>5.3)&(zone[:,0]<7.9)&(zone[:,1]>-1.9)&(zone[:,1]<1.1)]
hz = head_zone[head_zone[:,2] > z_ground+0.3]
hh, he = np.histogram(hz[:,2], bins=15)
z_floor = (he[np.argmax(hh)] + he[np.argmax(hh)+1])/2
print(f"[3] 车厢底 z = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")

# 货物: 车厢底以上, 离地 0.3~3.5m, 剔除红点(车头)
cargo = zone[(zone[:,2] >= z_floor + 0.05) & (zone[:,2] < z_ground + 3.5)]
cargo_rgb = zone_rgb[(zone[:,2] >= z_floor + 0.05) & (zone[:,2] < z_ground + 3.5)]
cargo_red = (cargo_rgb[:,0]>0.45)&(cargo_rgb[:,0]>cargo_rgb[:,1]*1.5)&(cargo_rgb[:,0]>cargo_rgb[:,2]*1.5)
cargo = cargo[~cargo_red]
print(f"[4] 货物(剔车头红): {len(cargo):,}")

cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
       cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
if cb:
    print(f"[5] 货物: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m")

    # 车身: 地面之上 ~ 车厢底+0.3 (剔红)
    body = zone[(zone[:,2] > z_ground+0.1) & (zone[:,2] < z_floor+0.35)]
    body_rgb = zone_rgb[(zone[:,2] > z_ground+0.1) & (zone[:,2] < z_floor+0.35)]
    body_red = (body_rgb[:,0]>0.45)&(body_rgb[:,0]>body_rgb[:,1]*1.5)&(body_rgb[:,0]>body_rgb[:,2]*1.5)
    body = body[~body_red]
    print(f"[6] 车身: {len(body):,}")

    data = {
        "meta": {"scene": "钢筋-货车(最终)", "z_ground": round(z_ground,2),
                 "z_floor": round(z_floor,2), "head": [6.4, -0.6],
                 "note": "红=车头 蓝=车身 绿=工字钢货物"},
        "head": head.tolist(), "body": body.tolist(), "cargo": cargo.tolist(),
        "cargo_bbox": [round(x,2) for x in cb],
    }
    jpath = os.path.join(OUT, "gangjin_final2.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"\n保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
