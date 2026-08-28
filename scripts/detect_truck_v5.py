# -*- coding: utf-8 -*-
"""detect_truck_v5.py — 货车识别 v5: 车厢底条带扫描法 (最终).
核心: 车厢底 = 离地 0.4-2.5m 的连续水平平面, 沿某方向延伸 6-22m.
在车厢底 z 带内, 对 x-y 平面做 1m 网格, 找"沿 x 或沿 y 延伸的长条高密度区".

流程:
  1. 下采样 + 地面 z 主峰
  2. 离地次峰 = 车厢底 z
  3. 车厢底带: 1m 网格密度 → 找连续长条 (候选车厢)
  4. 每个长条: 用更细 0.5m 网格验证"平面度" (z 方差小)
  5. 车厢底上方 = 货物
"""
import numpy as np
import os
import json
from collections import defaultdict
from scipy import ndimage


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


def find_floor_z(ds, z_ground, bins=40, min_pts=1500):
    """地面之上 0.4-2.5m 的显著次峰 = 车厢底 z."""
    low = ds[(ds[:, 2] > z_ground + 0.4) & (ds[:, 2] < z_ground + 2.5)]
    if len(low) < min_pts:
        return None
    hist, edges = np.histogram(low[:, 2], bins=bins)
    peak = int(np.argmax(hist))
    if hist[peak] < min_pts:
        return None
    return (edges[peak] + edges[peak + 1]) / 2


def scan_floor_strips(ds, z_floor, z_ground, band=0.3, cell=0.5):
    """
    在车厢底带内扫描长条高密度区.
    1m 网格找候选 → 0.5m 细网格验证平面度.
    返回候选车厢底列表.
    """
    band_pts = ds[(ds[:, 2] > z_floor - band) & (ds[:, 2] < z_floor + band)]
    if len(band_pts) < 500:
        return []
    x0, y0 = band_pts[:, 0].min(), band_pts[:, 1].min()
    # 粗网格 1m 找高密度格
    c1 = 1.0
    gx1 = np.floor((band_pts[:, 0] - x0) / c1).astype(int)
    gy1 = np.floor((band_pts[:, 1] - y0) / c1).astype(int)
    cells1 = defaultdict(int)
    for i in range(len(band_pts)):
        cells1[(gx1[i], gy1[i])] += 1
    ngx, ngy = gx1.max() + 1, gy1.max() + 1
    grid1 = np.zeros((ngx, ngy), dtype=bool)
    for (cx, cy), v in cells1.items():
        grid1[cx, cy] = v > 15  # 1m 格 >15 点
    labeled, n = ndimage.label(grid1)

    results = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labeled == i)
        Lx = (xs.max() - xs.min() + 1) * c1
        Ly = (ys.max() - ys.min() + 1) * c1
        L, W = max(Lx, Ly), min(Lx, Ly)
        # 长条: 长 6-25m
        if not (6 < L < 25):
            continue
        # 细网格 0.5m 验证平面度
        wx0, wy0 = x0 + xs.min() * c1, y0 + ys.min() * c1
        wx1, wy1 = x0 + (xs.max() + 1) * c1, y0 + (ys.max() + 1) * c1
        sub = band_pts[(band_pts[:, 0] > wx0) & (band_pts[:, 0] < wx1)
                       & (band_pts[:, 1] > wy0) & (band_pts[:, 1] < wy1)]
        if len(sub) < 300:
            continue
        # 0.5m 格 z 方差
        c2 = 0.5
        gx2 = np.floor((sub[:, 0] - wx0) / c2).astype(int)
        gy2 = np.floor((sub[:, 1] - wy0) / c2).astype(int)
        cells2 = defaultdict(list)
        for k in range(len(sub)):
            cells2[(gx2[k], gy2[k])].append(k)
        flat_count = 0
        total_pts = 0
        for (cx, cy), idxs in cells2.items():
            if len(idxs) >= 4:
                total_pts += len(idxs)
                if sub[idxs, 2].var() < 0.03:
                    flat_count += len(idxs)
        # 平面度: 平面点占比
        flat_ratio = flat_count / max(total_pts, 1)
        # 宽 1.5-5m (用细网格重算宽)
        g2_shape = (gx2.max() + 1, gy2.max() + 1)
        grid2 = np.zeros(g2_shape, dtype=bool)
        for (cx, cy), idxs in cells2.items():
            if len(idxs) >= 4 and sub[idxs, 2].var() < 0.03:
                grid2[cx, cy] = True
        ly2, lx2 = np.nonzero(grid2)
        if len(lx2) == 0:
            continue
        L2 = (lx2.max() - lx2.min() + 1) * c2
        W2 = (ly2.max() - ly2.min() + 1) * c2
        Wm, Lm = min(L2, W2), max(L2, W2)
        if not (1.5 < Wm < 5.0):
            continue
        if flat_ratio < 0.5:
            continue
        results.append({
            "bbox": [wx0, wx1, wy0, wy1, z_floor - band, z_floor + band],
            "center": [(wx0 + wx1) / 2, (wy0 + wy1) / 2],
            "length_m": round(float(Lm), 2),
            "width_m": round(float(Wm), 2),
            "z_floor": round(float(z_floor), 2),
            "flat_ratio": round(float(flat_ratio), 2),
            "pts": int(total_pts),
        })
    return results


def detect_truck(pts, params=None):
    P = {"voxel_m": 0.05, "cargo_z_offset": 0.25, "cargo_max_h": 6.0, "margin": 1.2}
    P.update(params or {})

    ds = downsample(pts, P["voxel_m"])
    print(f"[1] 下采样: {len(ds):,} pts")
    z_ground = find_ground_z(ds)
    print(f"[2] 地面 z = {z_ground:.2f}m")
    z_floor = find_floor_z(ds, z_ground)
    if z_floor is None:
        return {"truck_found": False, "reason": "no floor peak"}
    print(f"[3] 车厢底 z = {z_floor:.2f}m (离地 {z_floor - z_ground:.2f}m)")

    strips = scan_floor_strips(ds, z_floor, z_ground)
    print(f"[4] 找到 {len(strips)} 个车厢底条带:")
    for s in strips:
        print(f"    L={s['length_m']}m W={s['width_m']}m flat={s['flat_ratio']} "
              f"@({s['center'][0]:.1f},{s['center'][1]:.1f})")

    if not strips:
        return {"truck_found": False, "reason": "no floor strip"}

    trucks = []
    for si, s in enumerate(strips):
        bbox = s["bbox"]
        m = P["margin"]
        in_box = ((ds[:, 0] > bbox[0] - m) & (ds[:, 0] < bbox[1] + m)
                  & (ds[:, 1] > bbox[2] - m) & (ds[:, 1] < bbox[3] + m))
        body = ds[in_box & (ds[:, 2] > z_ground + 0.1) & (ds[:, 2] < s["z_floor"] + 0.5)]
        cargo = ds[in_box & (ds[:, 2] > s["z_floor"] + P["cargo_z_offset"])
                   & (ds[:, 2] < s["z_floor"] + P["cargo_max_h"])]
        print(f"[5] 货车{si+1}: 车身{len(body):,} 货物{len(cargo):,}")
        cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
               cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
        trucks.append({
            "id": f"truck{si+1}",
            "truck_center": s["center"],
            "truck_length_m": s["length_m"],
            "truck_width_m": s["width_m"],
            "z_floor": s["z_floor"],
            "body_pts": body.tolist(),
            "cargo_pts": cargo.tolist(),
            "cargo_bbox": cb,
            "cargo_count": int(len(cargo)),
        })
    return {"truck_found": True, "trucks": trucks,
            "z_ground": round(float(z_ground), 2),
            "z_floor": round(float(z_floor), 2)}


def main():
    import sys
    las_in = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else r"C:\code\coding-test\measure_demo\output"
    print(f"=== 货车识别 v5: {os.path.basename(las_in)} ===")
    pts = load_points(las_in)
    print(f"加载: {len(pts):,} pts")
    result = detect_truck(pts)
    jpath = os.path.join(out_dir, "detect_truck_v5_result.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果 -> {jpath}")


if __name__ == "__main__":
    main()
