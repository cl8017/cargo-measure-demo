# -*- coding: utf-8 -*-
"""cut_gangjin_final7.py — 钢筋货车最终精确切割 (v7: 斜条货物).
关键发现: 货物是"斜向长条" (x 13.5 y1.5 → x 25 y5).
x 10-13 = 车厢前部凹陷(剔除). 
用 2D 密度连通域 + 沿 x 的 y 中位线, 精确提取货物.
"""
import numpy as np
import laspy
import json, os
from collections import defaultdict
from scipy import ndimage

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
print(f"地面={z_ground:.2f}")

# 货物点: z 0.7-1.8 (高层), 剔除 x<13 (凹陷区)
cargo_pts = ds[(ds[:,0]>13.3)&(ds[:,0]<26)&(ds[:,1]>-1)&(ds[:,1]<6.5)
               & (ds[:,2]>z_ground+0.7)&(ds[:,2]<z_ground+1.8)]
print(f"货物候选(x>13.3, z>0.7): {len(cargo_pts):,}")

# 0.5m 网格密度连通域
cell = 0.5
x0, y0 = 13, -1
gx = np.floor((cargo_pts[:,0]-x0)/cell).astype(int)
gy = np.floor((cargo_pts[:,1]-y0)/cell).astype(int)
cells = defaultdict(list)
for i in range(len(cargo_pts)):
    cells[(gx[i], gy[i])].append(i)
ngx, ngy = int((26-13)//cell)+1, int((6.5+1)//cell)+1
grid = np.zeros((ngy, ngx), dtype=bool)
for (cx, cy), idxs in cells.items():
    if 0 <= cx < ngx and 0 <= cy < ngy:
        grid[cy, cx] = len(idxs) > 30
labeled, n = ndimage.label(grid)
print(f"连通域: {n}")

# 最大连通域 = 货物主体
best = None
for i in range(1, n+1):
    ys, xs = np.nonzero(labeled == i)
    if len(xs) < 10:
        continue
    npts = sum(len(cells[(int(xs[j]), int(ys[j]))]) for j in range(len(xs)))
    if best is None or npts > best[0]:
        best = (npts, i)
if best:
    _, bi = best
    ys, xs = np.nonzero(labeled == bi)
    wx0 = x0+xs.min()*cell; wx1 = x0+(xs.max()+1)*cell
    wy0 = y0+ys.min()*cell; wy1 = y0+(ys.max()+1)*cell
    print(f"★ 货物主体连通域: x[{wx0:.1f},{wx1:.1f}] y[{wy0:.1f},{wy1:.1f}]")
    # 提取该连通域内的货物点
    in_dom = np.zeros(len(cargo_pts), bool)
    for j in range(len(xs)):
        idxs = cells.get((int(xs[j]), int(ys[j])), [])
        in_dom[idxs] = True
    cargo = cargo_pts[in_dom]
    print(f"  货物点: {len(cargo):,}")
    cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
           cargo[:,2].min(), cargo[:,2].max()])
    print(f"  尺寸: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m")

    # 车身 + 车头
    body_mask = ((ds[:,0]>9)&(ds[:,0]<26.5)&(ds[:,1]>-1.5)&(ds[:,1]<6.5)
                 & (ds[:,2]>z_ground+0.3)&(ds[:,2]<z_ground+2.5))
    body = ds[body_mask]
    body_rgb = ds_rgb[body_mask]
    # 剔除货物区
    excl = ((body[:,0]>cb[0]-0.3)&(body[:,0]<cb[1]+0.3)&(body[:,1]>cb[2]-0.3)&(body[:,1]<cb[3]+0.3)
            & (body[:,2]>z_ground+0.6))
    body = body[~excl]
    body_rgb = body_rgb[~excl]
    body_red = (body_rgb[:,0]>0.45)&(body_rgb[:,0]>body_rgb[:,1]*1.5)&(body_rgb[:,0]>body_rgb[:,2]*1.5)
    body = body[~body_red]
    print(f"  车身: {len(body):,}")

    head = ds[((ds_rgb[:,0]>0.45)&(ds_rgb[:,0]>ds_rgb[:,1]*1.5)&(ds_rgb[:,0]>ds_rgb[:,2]*1.5))
              & (ds[:,0]>9)&(ds[:,0]<26.5)&(ds[:,1]>-1.5)&(ds[:,1]<6.5)]
    print(f"  红轮廓: {len(head):,}")

    # 保存
    data = {
        "meta": {"scene": "钢筋-货车(斜条货物)", "z_ground": round(z_ground,2),
                 "note": "红=车厢轮廓 蓝=车身 绿=货物"},
        "head": head.tolist(), "body": body.tolist(), "cargo": cargo.tolist(),
        "cargo_bbox": [round(x,2) for x in cb],
    }
    jpath = os.path.join(OUT, "gangjin_final7.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
