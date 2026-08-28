# -*- coding: utf-8 -*-
"""
detect_truck_v4.py — 货车识别 v4 (精修版, 基于车厢底平面特征)

已验证特征 (载货车场景):
  地面 z = -1.69m
  车厢底 z = -0.60m (离地 ~1.09m, 连续水平平面)
  车厢底 bbox: x[4,18] y[-2.2,1.9] (长轴沿 y, ~14m)
  货物 = 车厢底上方

流程:
  1. 下采样 + 地面 z 主峰
  2. 离地 z 直方图次峰 = 车厢底
  3. 车厢底带网格连通域 → 最长连续平面 = 车厢底
  4. 车厢底 bbox 外扩 = 车身范围; 上方 = 货物
  5. 输出: 车身点(蓝) + 货物点(绿) + 尺寸
"""
import numpy as np
import os
import json


def load_points(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".las", ".laz"):
        import laspy
        las = laspy.read(path)
        return np.column_stack([las.x, las.y, las.z])
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(path).points)


def downsample(pts, voxel=0.05):
    if len(pts) == 0:
        return pts
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


def find_ground_z(ds, bins=60):
    hist, edges = np.histogram(ds[:, 2], bins=bins)
    return (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2


def find_floor_z(ds, z_ground, bins=40, min_pts=1000):
    """地面之上 0.4-2.5m 的显著次峰 = 车厢底 z."""
    low = ds[(ds[:, 2] > z_ground + 0.4) & (ds[:, 2] < z_ground + 2.5)]
    if len(low) < min_pts:
        return None
    hist, edges = np.histogram(low[:, 2], bins=bins)
    peak = int(np.argmax(hist))
    if hist[peak] < min_pts:
        return None
    return (edges[peak] + edges[peak + 1]) / 2


def find_floor_bbox(ds, z_floor, z_ground, band=0.5, cell=0.3, min_cell=2):
    """
    找车厢底长条平面.
    不在窄 z band 找(会被其他平面干扰), 而是在 z_floor ± band 带内,
    对所有"水平平面点"聚类, 找连续长条.
    """
    from collections import defaultdict
    from scipy import ndimage
    # 车厢底带: z_floor ± band
    band_pts = ds[(ds[:, 2] > z_floor - band) & (ds[:, 2] < z_floor + band)]
    if len(band_pts) < 500:
        return None
    x0, y0 = band_pts[:, 0].min(), band_pts[:, 1].min()
    gx = np.floor((band_pts[:, 0] - x0) / cell).astype(int)
    gy = np.floor((band_pts[:, 1] - y0) / cell).astype(int)
    cell_pts = defaultdict(list)
    for i in range(len(band_pts)):
        cell_pts[(gx[i], gy[i])].append(i)
    # 每个格子的 z 方差: 水平平面 (方差小)
    cell_zvar = {}
    for (cx, cy), idxs in cell_pts.items():
        if len(idxs) >= 4:
            cell_zvar[(cx, cy)] = band_pts[idxs, 2].var()
    # 水平格: 方差 < 0.03
    grid = np.zeros((gx.max() + 1, gy.max() + 1), dtype=bool)
    for (cx, cy), v in cell_zvar.items():
        grid[cx, cy] = v < 0.03
    labeled, n = ndimage.label(grid)
    best = None
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labeled == i)
        L = (xs.max() - xs.min() + 1) * cell
        W = (ys.max() - ys.min() + 1) * cell
        npts = sum(len(cell_pts[(xs[j], ys[j])]) for j in range(len(xs)))
        if npts < 500:
            continue
        # 长条平面: 长 6-25m, 宽 1.5-5m
        if 6 < max(L, W) < 25 and 1.5 < min(L, W) < 5:
            if best is None or npts > best[0]:
                best = (npts, L, W, x0 + xs.min() * cell, y0 + ys.min() * cell,
                        x0 + xs.max() * cell + cell, y0 + ys.max() * cell + cell)
    if not best:
        return None
    npts, L, W, xmin, ymin, xmax, ymax = best
    bbox6 = [xmin, xmax, ymin, ymax, z_floor - band, z_floor + band]
    center = [(xmin + xmax) / 2, (ymin + ymax) / 2]
    length = max(L, W)
    width = min(L, W)
    return bbox6, center, length, width, npts


def detect_truck(pts, params=None):
    P = {"voxel_m": 0.05, "floor_band": 0.2, "cargo_z_offset": 0.25,
         "cargo_max_h": 6.0, "margin": 1.2}
    P.update(params or {})

    ds = downsample(pts, P["voxel_m"])
    print(f"[1] 下采样: {len(ds):,} pts")

    z_ground = find_ground_z(ds)
    print(f"[2] 地面 z = {z_ground:.2f}m")

    z_floor = find_floor_z(ds, z_ground)
    if z_floor is None:
        return {"truck_found": False, "reason": "no floor peak"}
    print(f"[3] 车厢底 z = {z_floor:.2f}m (离地 {z_floor - z_ground:.2f}m)")

    res = find_floor_bbox(ds, z_floor, z_ground, band=P["floor_band"])
    if res is None:
        return {"truck_found": False, "reason": "no floor plane"}
    bbox6, center, length, width, npts = res
    print(f"[4] 车厢底平面: {length:.1f}m x {width:.1f}m "
          f"@({center[0]:.1f},{center[1]:.1f}) 点{npts}")

    # 车身 + 货物
    xmin, xmax, ymin, ymax, zmin, zmax = bbox6
    m = P["margin"]
    in_box = ((ds[:, 0] > xmin - m) & (ds[:, 0] < xmax + m)
              & (ds[:, 1] > ymin - m) & (ds[:, 1] < ymax + m))
    # 车身: 地面之上 ~ 车厢底+0.5
    body = ds[in_box & (ds[:, 2] > z_ground + 0.1) & (ds[:, 2] < z_floor + 0.5)]
    # 货物: 车厢底 + offset 之上
    cargo = ds[in_box & (ds[:, 2] > z_floor + P["cargo_z_offset"])
               & (ds[:, 2] < z_floor + P["cargo_max_h"])]
    print(f"[5] 车身: {len(body):,}pts  货物: {len(cargo):,}pts")

    cb = (None if len(cargo) == 0 else
          [cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
           cargo[:,2].min(), cargo[:,2].max()])
    if cb:
        print(f"    货物 bbox: {cb[1]-cb[0]:.1f}m x {cb[3]-cb[2]:.1f}m x {cb[5]-cb[4]:.1f}m")

    result = {
        "truck_found": True,
        "z_ground": round(float(z_ground), 2),
        "z_floor": round(float(z_floor), 2),
        "truck_center": [round(center[0], 1), round(center[1], 1)],
        "truck_length_m": round(float(length), 2),
        "truck_width_m": round(float(width), 2),
        "truck_bbox": [round(xmin-m,1), round(xmax+m,1), round(ymin-m,1), round(ymax+m,1),
                       round(float(z_ground),2), round(float(max(z_floor+2, z_floor+1)),2)],
        "body_pts": body.tolist(),
        "cargo_pts": cargo.tolist(),
        "cargo_bbox": cb,
        "cargo_count": int(len(cargo)),
    }
    return result


def main():
    import sys
    las_in = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else r"C:\code\coding-test\measure_demo\output"
    print(f"=== 货车识别 v4: {os.path.basename(las_in)} ===")
    pts = load_points(las_in)
    print(f"加载: {len(pts):,} pts")
    result = detect_truck(pts)
    jpath = os.path.join(out_dir, "detect_truck_v4_result.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果 -> {jpath}")


if __name__ == "__main__":
    main()
