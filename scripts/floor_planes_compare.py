# -*- coding: utf-8 -*-
"""floor_planes_compare.py — 对比两场景的"车厢底水平面"形态.
找车厢底次峰 z, 在该高度做 0.5m 网格, 找"长窄连续平面".
这是货车最本质的特征: 车厢底板 = 长×窄×平."""
import numpy as np
import laspy

def analyze(path, name):
    print(f"\n{'='*55}\n=== {name} ===")
    las = laspy.read(path)
    pts = np.column_stack([las.x, las.y, las.z])
    comb = (np.floor(pts / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    ds = pts[idx]
    hist, edges = np.histogram(ds[:, 2], bins=60)
    z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2

    # 离地次峰
    low = ds[(ds[:,2] > z_ground+0.4) & (ds[:,2] < z_ground+2.0)]
    h2, e2 = np.histogram(low[:,2], bins=30)
    z_floor = (e2[np.argmax(h2)] + e2[np.argmax(h2)+1])/2
    print(f"地面={z_ground:.2f} 车厢底次峰={z_floor:.2f} 离地={z_floor-z_ground:.2f}")

    # 车厢底带 ±0.25
    band = ds[(ds[:,2] > z_floor-0.25) & (ds[:,2] < z_floor+0.25)]
    print(f"车厢底带点: {len(band):,}")

    # 0.5m 网格
    from collections import defaultdict
    cell = 0.5
    x0, y0 = band[:,0].min(), band[:,1].min()
    gx = np.floor((band[:,0]-x0)/cell).astype(int)
    gy = np.floor((band[:,1]-y0)/cell).astype(int)
    cells = defaultdict(int)
    for i in range(len(band)):
        cells[(gx[i], gy[i])] += 1
    ngx, ngy = gx.max()+1, gy.max()+1
    grid = np.zeros((ngx, ngy), dtype=bool)
    for (cx, cy), v in cells.items():
        grid[cx, cy] = v > 15  # 每格 >15 点 = 有平面
    from scipy import ndimage
    labeled, n = ndimage.label(grid)
    print(f"水平面连通域: {n} 个")

    # 找"长窄平面" = 货车车厢底
    for i in range(1, n+1):
        ys, xs = np.nonzero(labeled == i)
        Lx = (xs.max()-xs.min()+1)*cell
        Ly = (ys.max()-ys.min()+1)*cell
        L, W = max(Lx,Ly), min(Lx,Ly)
        npts = sum(cells.get((xs[j], ys[j]), 0) for j in range(len(xs)))
        if npts < 300:
            continue
        wx = x0 + xs.min()*cell
        wy = y0 + ys.min()*cell
        # 长窄 = 货车
        mark = "  ← 货车车厢底!" if (8 < L < 25 and 1.5 < W < 4.0 and L/max(W,0.1) > 3) else ""
        print(f"  域{i}: {L:.1f}x{W:.1f} 点{npts} @({wx:.1f},{wy:.1f}){mark}")

analyze(r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las", "载货车")
analyze(r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las", "钢筋")
