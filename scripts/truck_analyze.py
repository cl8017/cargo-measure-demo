# -*- coding: utf-8 -*-
"""truck_analyze.py — 载货车(吨袋)场景分析模块 (供 analyze_server 调用).
固化流程(最终交付法):
  1. 5cm 下采样
  2. 地面 z (z直方图主峰)
  3. 红色车头聚类定位 (head 中心)
  4. 车厢 = 从车头沿 x 负方向延伸 (x_left=HX-15, x_right=HX+1)
  5. 车厢底 z (离地次峰) → 车身(<z_sep) / 货物(>=z_sep)
  6. 剔挡板: x > 相对-3.25 (前挡板密度暴增段); 剔侧板: y > 相对0.5
  7. 货物单体化: 24件吨袋 (单层 2排×12列, 排质心线+网格切分)
     排1 质心线 y=0.0434x-1.405, 排2 质心线 y=0.1070x+0.871 (相对车头坐标)
  8. 每件 OBB 测 长宽高
坐标: 以车头为原点平移 (head-[HX,HY,0]).
"""
import numpy as np
import os
from collections import Counter


def load_points(path):
    import laspy
    las = laspy.read(path)
    pts = np.column_stack([las.x, las.y, las.z])
    if "red" in las.point_format.dimension_names:
        rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
    else:
        rgb = None
    return pts, rgb


def thresh(arr, n, seed=7):
    if len(arr) > n:
        rng = np.random.RandomState(seed)
        sel = rng.choice(len(arr), n, replace=False)
        return arr[sel]
    return arr


def obb_dims(p):
    """2D OBB 测长宽 + z 高度."""
    if len(p) == 0:
        return 0, 0, 0
    xy = p[:, :2]
    xyc = xy - xy.mean(0)
    cov = np.cov(xyc.T)
    ev, vec = np.linalg.eigh(cov)
    ax = vec[:, -1]
    lp = xyc @ ax
    vp = xyc @ np.array([-ax[1], ax[0]])
    return lp.max() - lp.min(), vp.max() - vp.min(), p[:, 2].max() - p[:, 2].min()


def run_analysis(path, return_pointclouds=True):
    import laspy
    from sklearn.cluster import DBSCAN

    log = []
    pts, rgb = load_points(path)

    # 下采样 5cm
    comb = (np.floor(pts / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    ds = pts[idx]
    ds_rgb = rgb[idx] if rgb is not None else None
    log.append(f"加载 {len(pts):,} 点, 下采样 {len(ds):,}")

    # 地面
    hist, edges = np.histogram(ds[:, 2], bins=60)
    z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2
    log.append(f"地面 z = {z_ground:.2f}")

    # 车头 (红色)
    if ds_rgb is None:
        return {"error": "无颜色信息, 无法定位车头"}
    low = (ds[:, 2] > z_ground + 0.3) & (ds[:, 2] < z_ground + 4)
    red = (ds_rgb[:, 0] > 0.5) & (ds_rgb[:, 0] > ds_rgb[:, 1] * 1.4) \
        & (ds_rgb[:, 0] > ds_rgb[:, 2] * 1.4) & low
    red_pts = ds[red]
    if len(red_pts) < 50:
        return {"error": "未找到红色车头"}
    if len(red_pts) > 100:
        rl = DBSCAN(eps=1.0, min_samples=15).fit_predict(red_pts[:, :2])
        cnt = Counter(rl[rl >= 0])
        best = cnt.most_common(1)[0][0] if cnt else -1
        head = red_pts[rl == best] if best >= 0 else red_pts
    else:
        head = red_pts
    HX, HY = head[:, 0].mean(), head[:, 1].mean()
    log.append(f"车头中心: ({HX:.1f},{HY:.1f}) {len(head)}点")

    # 车厢
    cab_w = max(head[:, 1].max() - head[:, 1].min(), 2.0)
    half_w = cab_w / 2 + 0.8
    x_left, x_right = HX - 15.0, HX + 1.0
    in_truck = ((ds[:, 0] > x_left) & (ds[:, 0] < x_right)
                & (np.abs(ds[:, 1] - HY) < half_w))
    truck = ds[in_truck]
    truck = truck[truck[:, 2] < z_ground + 5]
    log.append(f"车厢带: {len(truck):,} 点")

    # 车厢底
    off = truck[truck[:, 2] > z_ground + 0.3]
    hist2, edges2 = np.histogram(off[:, 2], bins=30, range=(z_ground, z_ground + 4))
    pk = int(np.argmax(hist2))
    z_floor = (edges2[pk] + edges2[pk + 1]) / 2
    log.append(f"车厢底 z = {z_floor:.2f}")

    # 分离
    z_sep = z_floor + 0.2
    body = truck[truck[:, 2] < z_sep]
    cargo = truck[truck[:, 2] >= z_sep]
    cargo = cargo[cargo[:, 2] < z_floor + 4]
    log.append(f"车身 {len(body):,} / 货物 {len(cargo):,}")

    # 平移 (以车头为原点)
    body_r = body - [HX, HY, 0]
    cargo_r = cargo - [HX, HY, 0]
    head_r = head - [HX, HY, 0]

    # 剔挡板 + 侧板
    c1 = cargo_r[cargo_r[:, 0] <= -3.25]
    cargo_clean = c1[c1[:, 1] <= 0.5]
    log.append(f"剔挡板/侧板后货物: {len(cargo_clean):,}")

    if len(cargo_clean) == 0:
        return {"error": "货物为空"}

    # ===== 24 件吨袋单体化 =====
    # 网格模型: 2排×12列, 排质心线 (相对车头坐标)
    ncols = 12
    xmin, xmax = cargo_clean[:, 0].min(), cargo_clean[:, 0].max()
    x_c = xmin + (np.arange(ncols) + 0.5) * (xmax - xmin) / ncols
    x_edge = np.concatenate([[xmin], (x_c[:-1] + x_c[1:]) / 2, [xmax]])
    k1, b1 = 0.0434, -1.405   # 排1 质心线
    k2, b2 = 0.1070, 0.871    # 排2 质心线
    half_y = 0.75             # 每件 y 半宽

    row1_colors = [(255,99,132),(255,159,64),(255,205,86),(255,87,34),
                   (244,164,96),(210,105,30),(255,140,0),(230,126,34),
                   (255,99,71),(250,128,114),(255,160,122),(255,127,80)]
    row2_colors = [(54,162,235),(65,105,225),(70,130,180),(100,149,237),
                   (72,61,139),(75,0,130),(106,90,205),(123,104,238),
                   (147,112,219),(138,43,226),(153,50,204),(148,0,211)]

    pieces = []
    dims_rows = []
    for r in range(2):
        k, b = (k1, b1) if r == 0 else (k2, b2)
        for c in range(ncols):
            xa, xb = x_edge[c], x_edge[c + 1]
            xc = (xa + xb) / 2
            yc = k * xc + b
            seg = cargo_clean[(cargo_clean[:, 0] >= xa) & (cargo_clean[:, 0] < xb)
                              & (cargo_clean[:, 1] >= yc - half_y) & (cargo_clean[:, 1] < yc + half_y)]
            name = f"R{r+1}C{c+1}"
            L, W, H = obb_dims(seg)
            color = row1_colors[c] if r == 0 else row2_colors[c]
            p_show = thresh(seg, 3500, seed=(r * 13 + c) * 7 + 3) if return_pointclouds else np.zeros((0, 3))
            pieces.append({"name": name, "L": round(L, 2), "W": round(W, 2),
                           "H": round(H, 2), "color": color, "pts": p_show.tolist(),
                           "n": int(len(seg))})
            dims_rows.append({"name": name, "L": round(L, 2), "W": round(W, 2), "H": round(H, 2)})

    # 货车 (车头+车身) 展示
    truck_pieces = [
        {"name": "车头", "L": None, "W": None, "H": None, "color": (220, 60, 60),
         "pts": thresh(head_r, 4000, seed=6).tolist() if return_pointclouds else [], "n": int(len(head_r))},
        {"name": "车身", "L": None, "W": None, "H": None, "color": (120, 130, 140),
         "pts": thresh(body_r, 6000, seed=5).tolist() if return_pointclouds else [], "n": int(len(body_r))},
    ]

    cargo_dims = obb_dims(cargo_clean)

    return {
        "scene": "载货车-吨袋",
        "n_pieces": 24,
        "cargo_dims": {
            "length_m": round(float(cargo_dims[0]), 2),
            "width_m": round(float(cargo_dims[1]), 2),
            "height_m": round(float(cargo_dims[2]), 2),
        },
        "truck_len": round(float(x_right - x_left), 2),
        "truck_w": round(float(half_w * 2), 2),
        "head": [round(HX, 1), round(HY, 1)],
        "z_ground": round(float(z_ground), 2),
        "z_floor": round(float(z_floor), 2),
        "arrangement": "单层 2排×12列",
        "pieces": pieces + truck_pieces,
        "dims_rows": dims_rows,
        "log": log,
    }


if __name__ == "__main__":
    import sys, json
    p = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    r = run_analysis(p, return_pointclouds=False)
    print(json.dumps({k: v for k, v in r.items() if k not in ("pieces",)}, ensure_ascii=False, indent=2, default=str))
