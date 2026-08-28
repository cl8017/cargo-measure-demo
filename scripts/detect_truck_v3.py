# -*- coding: utf-8 -*-
"""
detect_truck_v3.py — 货车识别 v3 (最终通用版)

核心特征 (不依赖颜色/货物类型):
  [F1] 地面: 全场景 z 直方图主峰 (地面点最多)
  [F2] 车厢底: 地面之上 z 直方图的显著次峰 (车厢底板, 离地 0.5-1.5m)
  [F3] 车厢底是"长窄平": 车厢底平面沿车长延伸 6-20m, 宽 2-4m, 长宽比>2.5
  [F4] 货物 = 车厢底上方点 (z > 车厢底 + 0.3, 且 < 车厢底+6m)

流程:
  1. 读点云 + 5cm 下采样
  2. z 直方图 → 地面主峰 → 剔除地面
  3. z 直方图 → 找离地 0.5-1.5m 的显著次峰 = 车厢底候选高度
  4. 在候选高度带内, 0.3m 网格 + 连通域找"长窄平面" = 车厢底
  5. 车厢底上方 = 货物; 车厢底+周围 = 车身
  6. 输出完整货车 (车身+货物)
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


def find_cargo_floor_z(ds, z_ground, bins=30, min_pts=3000):
    """
    [F2] 找车厢底 z: 地面之上 0.4-2m 内的显著次峰.
    返回车厢底 z 或 None.
    """
    low = ds[(ds[:, 2] > z_ground + 0.3) & (ds[:, 2] < z_ground + 3.0)]
    if len(low) < min_pts:
        return None
    hist, edges = np.histogram(low[:, 2], bins=bins)
    peak = int(np.argmax(hist))
    if hist[peak] < min_pts:
        return None
    return (edges[peak] + edges[peak + 1]) / 2


def find_floor_planes(ds, z_floor, z_ground, cell=0.3, min_per_cell=5):
    """
    [F3] 在车厢底 z 附近 (z_floor ± 0.15) 找水平平面点, 网格连通域找长窄平面.
    返回车厢底平面列表: {bbox, center, length, width, z_floor, pts}
    """
    band = (ds[:, 2] > z_floor - 0.15) & (ds[:, 2] < z_floor + 0.15)
    pts = ds[band]
    if len(pts) < 500:
        return []
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    gx = np.floor((pts[:, 0] - x0) / cell).astype(int)
    gy = np.floor((pts[:, 1] - y0) / cell).astype(int)
    from collections import defaultdict
    cell_pts = defaultdict(list)
    for i in range(len(pts)):
        cell_pts[(gx[i], gy[i])].append(i)
    ngx, ngy = gx.max() + 1, gy.max() + 1
    grid = np.zeros((ngx, ngy), dtype=bool)
    for (cx, cy), idxs in cell_pts.items():
        grid[cx, cy] = len(idxs) > min_per_cell
    from scipy import ndimage
    labeled, n = ndimage.label(grid)
    planes = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labeled == i)
        L = (xs.max() - xs.min() + 1) * cell
        W = (ys.max() - ys.min() + 1) * cell
        # 点数
        npts = 0
        for j in range(len(xs)):
            npts += len(cell_pts.get((xs[j], ys[j]), []))
        # 长窄平面 = 货车车厢底
        if 6.0 < L < 22.0 and 1.5 < W < 4.5 and L / max(W, 0.1) > 2.2 and npts > 500:
            planes.append({
                "bbox": [x0 + xs.min() * cell, x0 + xs.max() * cell + cell,
                         y0 + ys.min() * cell, y0 + ys.max() * cell + cell,
                         z_floor - 0.15, z_floor + 0.15],
                "center": [x0 + (xs.min() + xs.max()) / 2 * cell + cell / 2,
                           y0 + (ys.min() + ys.max()) / 2 * cell + cell / 2],
                "length_m": round(float(L), 2),
                "width_m": round(float(W), 2),
                "z_floor": round(float(z_floor), 2),
                "pts": int(npts),
            })
    return planes


def detect_truck(pts, params=None):
    P = {"voxel_m": 0.05, "ground_thresh": 0.2,
         "floor_band_m": 0.15, "cargo_z_offset": 0.3, "cargo_max_h": 6.0}
    P.update(params or {})

    ds = downsample(pts, P["voxel_m"])
    print(f"[1] 下采样: {len(ds):,} pts")

    hist, edges = np.histogram(ds[:, 2], bins=60)
    z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2
    print(f"[2] 地面 z = {z_ground:.2f}m")

    z_floor = find_cargo_floor_z(ds, z_ground)
    if z_floor is None:
        print("[!] 未找到车厢底次峰")
        return {"truck_found": False}
    print(f"[3] 车厢底 z = {z_floor:.2f}m (离地 {z_floor - z_ground:.2f}m)")

    planes = find_floor_planes(ds, z_floor, z_ground)
    if not planes:
        print("[!] 未找到长窄平面(车厢底)")
        return {"truck_found": False}
    print(f"[4] 找到 {len(planes)} 个车厢底平面:")
    for p in planes:
        print(f"    L={p['length_m']}m W={p['width_m']}m @({p['center'][0]:.1f},{p['center'][1]:.1f})")

    # 5. 每个车厢: 车身 + 货物
    results = []
    for pi, p in enumerate(planes):
        bbox = p["bbox"]
        margin = 1.2
        in_box = ((ds[:, 0] > bbox[0] - margin) & (ds[:, 0] < bbox[1] + margin)
                  & (ds[:, 1] > bbox[2] - margin) & (ds[:, 1] < bbox[3] + margin))
        # 车身: 地面之上, 车厢底附近 + 下方(车轮/车架)
        body = ds[in_box & (ds[:, 2] > z_ground + 0.1) & (ds[:, 2] < p["z_floor"] + 0.3)]
        # 货物: 车厢底之上
        cargo = ds[in_box & (ds[:, 2] > p["z_floor"] + P["cargo_z_offset"])
                   & (ds[:, 2] < p["z_floor"] + P["cargo_max_h"])]
        # 车身含车头: 车厢延长段
        print(f"[5] 货车{pi+1}: 车身{len(body):,}pts 货物{len(cargo):,}pts")

        result = {
            "id": f"truck{pi+1}",
            "truck_bbox": [bbox[0]-margin, bbox[1]+margin, bbox[2]-margin, bbox[3]+margin,
                           float(z_ground), float(max(p["z_floor"] + 2, 0))],
            "center": p["center"],
            "length_m": p["length_m"],
            "width_m": p["width_m"],
            "z_floor": p["z_floor"],
            "body_pts": body.tolist(),
            "cargo_pts": cargo.tolist(),
            "cargo_bbox": ([cargo[:,0].min(), cargo[:,0].max(),
                            cargo[:,1].min(), cargo[:,1].max(),
                            cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None),
            "cargo_count": int(len(cargo)),
        }
        results.append(result)

    return {"truck_found": True, "trucks": results,
            "z_ground": round(float(z_ground), 2)}


def main():
    import sys
    las_in = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else r"C:\code\coding-test\measure_demo\output"
    print(f"=== 货车识别 v3: {os.path.basename(las_in)} ===")
    pts = load_points(las_in)
    print(f"加载: {len(pts):,} pts")
    result = detect_truck(pts)
    jpath = os.path.join(out_dir, "detect_truck_v3_result.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果 -> {jpath}")


if __name__ == "__main__":
    main()
