# -*- coding: utf-8 -*-
"""cut_by_redhead.py — 用红色车头锚定切割货车 (钢筋场景).
车头红簇 @(6.4,-0.6) x[5.3,7.9] y[-1.9,1.1].
以车头为中心, 沿 x 找车厢+货物.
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

# 车头
HX, HY = 6.4, -0.6
# 车头区域: x[5.3,7.9] y[-1.9,1.1]
hx0, hx1, hy0, hy1 = 5.0, 8.2, -2.2, 1.4
# 货车整体: 车头向 x 正方向延伸 (从分布看货物在 x 5.5-9, 车头在 x 6.4)
# 可能车头在中间, 车厢两端都有? 或车头一端, 车厢向 x 正
# 提取车头±8m 区域, 但严格限 y 车头宽
half_w = max((hy1-hy0)/2, 1.5)  # 车头半宽 ~1.8
print(f"[1] 车头半宽 {half_w:.1f}m")

in_strip = (np.abs(ds[:,0]-HX) < 8.5) & (np.abs(ds[:,1]-HY) < half_w + 0.5)
strip = ds[in_strip]
strip_rgb = ds_rgb[in_strip]
# 剔地面高空
keep = (strip[:,2] > z_ground+0.05) & (strip[:,2] < z_ground+5)
strip = strip[keep]; strip_rgb = strip_rgb[keep]
print(f"[2] 车头延伸带: {len(strip):,} pts")

# 沿 x 每 0.5m 分析 (车头→车厢→货物)
print("\n[3] 沿 x 分布:")
xmin, xmax = strip[:,0].min(), strip[:,0].max()
for xs in np.arange(xmin, xmax, 0.5):
    seg = strip[(strip[:,0]>xs)&(strip[:,0]<xs+0.5)]
    if len(seg) < 80:
        continue
    seg_rgb = strip_rgb[(strip[:,0]>xs)&(strip[:,0]<xs+0.5)]
    red_n = ((seg_rgb[:,0]>0.45)&(seg_rgb[:,0]>seg_rgb[:,1]*1.5)&(seg_rgb[:,0]>seg_rgb[:,2]*1.5)).sum()
    print(f"  x[{xs:5.1f},{xs+0.5:5.1f}]: {len(seg):>5,} 红{red_n:>4}  z[{seg[:,2].min():.2f},{seg[:,2].max():.2f}]")

# 车厢底 = 车头周围 z 主峰 (红簇 z -1.23~1.61, 车体 z 主峰)
# 取车头区域 (x 5.3-7.9) 离地点的 z 主峰 = 车厢底
head_zone = strip[(strip[:,0] > 5.3) & (strip[:,0] < 7.9) & (strip[:,1] > -1.9) & (strip[:,1] < 1.1)]
hz = head_zone[head_zone[:,2] > z_ground+0.3]
if len(hz) > 100:
    hh, he = np.histogram(hz[:,2], bins=20)
    z_floor = (he[np.argmax(hh)] + he[np.argmax(hh)+1])/2
    print(f"\n[4] 车厢底 z = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")

    # 货物: 车厢底以上
    body = strip[strip[:,2] < z_floor + 0.2]
    cargo = strip[strip[:,2] >= z_floor + 0.2]
    print(f"[5] 车身{len(body):,} 货物{len(cargo):,}")
    cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
           cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
    if cb:
        print(f"[6] 货物: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m")

    # 红车头
    red = (strip_rgb[:,0]>0.45)&(strip_rgb[:,0]>strip_rgb[:,1]*1.5)&(strip_rgb[:,0]>strip_rgb[:,2]*1.5)
    head = strip[red]
    print(f"[7] 红车头: {len(head):,}")

    data = {
        "meta": {"scene": "钢筋-货车(红色车头锚定)", "z_ground": round(z_ground,2),
                 "z_floor": round(z_floor,2), "head": [HX, HY],
                 "note": "红=车头 蓝=车身 绿=货物"},
        "head": head.tolist(), "body": body.tolist(), "cargo": cargo.tolist(),
        "cargo_bbox": cb,
    }
    jpath = os.path.join(OUT, "gangjin_redhead.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"\n保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
