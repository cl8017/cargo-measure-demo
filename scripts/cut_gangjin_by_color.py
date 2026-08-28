# -*- coding: utf-8 -*-
"""cut_gangjin_by_color.py — 钢筋货车最终切割 (颜色分离: 红车头 + 橙黄工字钢).
车头红簇 @(6.4,-0.6) x[5.3,7.9]. 货物 = 橙黄工字钢(在车厢内).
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

# 货车区: 车头(6.4,-0.6) + 车厢, 区域 x[4,11] y[-3,3]
cx, cy = 6.4, -0.6
in_zone = (np.abs(ds[:,0]-cx) < 6) & (np.abs(ds[:,1]-cy) < 3.5)
zone = ds[in_zone]; zone_rgb = ds_rgb[in_zone]
keep = (zone[:,2] > z_ground+0.05) & (zone[:,2] < z_ground+5)
zone = zone[keep]; zone_rgb = zone_rgb[keep]
print(f"[1] 货车区: {len(zone):,} pts")

# 红色车头
red = (zone_rgb[:,0]>0.45)&(zone_rgb[:,0]>zone_rgb[:,1]*1.5)&(zone_rgb[:,0]>zone_rgb[:,2]*1.5)
head = zone[red]
print(f"[2] 红车头: {len(head):,}  x[{head[:,0].min():.1f},{head[:,0].max():.1f}]")

# 橙黄工字钢 (货物)
orange = (zone_rgb[:,0]>0.35)&(zone_rgb[:,0]>zone_rgb[:,2]*1.7)&(zone_rgb[:,1]>0.15)&(zone_rgb[:,1]<0.7)
cargo_orange = zone[orange]
print(f"[3] 橙黄工字钢: {len(cargo_orange):,}")

# 车厢底: 用"非红非橙"的车体点 z 主峰
# 车体 = 车头红点下方附近
head_low = head[head[:,2] > z_ground+0.2]
if len(head_low):
    hh, he = np.histogram(head_low[:,2], bins=15)
    z_floor = (he[np.argmax(hh)] + he[np.argmax(hh)+1])/2
    print(f"[4] 车厢底 z = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")
else:
    z_floor = z_ground + 1.0
    print(f"[4] 默认车厢底 z = {z_floor:.2f}")

# 货物 = 橙黄工字钢(车厢底以上) + 车厢内其他货物点
cargo = zone[(zone[:,2] >= z_floor + 0.15) & (zone[:,2] < z_ground + 4)]
# 剔除车头红点 (车头不算货物)
cargo = cargo[~red[keep[:len(cargo)]*0+0] if False else np.ones(len(cargo), bool)]
# 更精确: 用颜色, 货物=橙黄, 车头=红
cargo_clean = zone[(zone[:,2] >= z_floor + 0.05) & (zone[:,2] < z_ground + 4) & orange]
body = zone[~((zone[:,2] >= z_floor - 0.1) & orange) & (zone[:,2] < z_floor + 0.4)]
print(f"[5] 货物(橙黄工字钢): {len(cargo_clean):,}")

# 货物 bbox
if len(cargo_clean):
    # 剔除红点
    cg_rgb = zone_rgb[(zone[:,2] >= z_floor + 0.05) & (zone[:,2] < z_ground + 4) & orange]
    not_red = ~((cg_rgb[:,0]>0.45)&(cg_rgb[:,0]>cg_rgb[:,1]*1.5)&(cg_rgb[:,0]>cg_rgb[:,2]*1.5))
    cargo_clean = cargo_clean[not_red]
    cb = ([cargo_clean[:,0].min(), cargo_clean[:,0].max(),
           cargo_clean[:,1].min(), cargo_clean[:,1].max(),
           cargo_clean[:,2].min(), cargo_clean[:,2].max()])
    print(f"[6] 货物: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m  n={len(cargo_clean):,}")

    data = {
        "meta": {"scene": "钢筋-货车(颜色分离)", "z_ground": round(z_ground,2),
                 "z_floor": round(z_floor,2),
                 "note": "红=车头 蓝=车身 绿=工字钢(橙黄)"},
        "head": head.tolist(), "body": body.tolist(),
        "cargo": cargo_clean.tolist(),
        "cargo_bbox": [round(x,2) for x in cb],
    }
    jpath = os.path.join(OUT, "gangjin_final.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"\n保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
