# -*- coding: utf-8 -*-
"""detect_truck_v2.py — 货车识别 v2: 基于"车厢底平面"特征.
核心思想: 货车最可靠的标志是"车厢底板"——一个长(6-20m)、窄(2-4m)、
平坦(高度稳定)的水平面。不管车上拉什么货物, 车厢底平面都在。

流程:
  1. 读点云 + 10cm 下采样 (快)
  2. z 直方图主峰 = 地面, 剔除地面
  3. 离地点: 对每个点用 kNN 求局部法向量 → 找水平(法向量≈z)点
  4. 水平点聚类(大 eps 连成长条) → 车厢底候选
  5. 验证: 长条 6-20m, 宽 2-4m, 平面度高
  6. 车厢底上方 0.2~4m = 货物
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


def downsample(pts, voxel):
    if len(pts) == 0:
        return pts
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


def horizontal_plane_points(pts, z_ground, normal_thresh=0.9, window=0.3):
    """
    找"水平平面"点: 每个点局部邻域拟合平面, 若法向量接近 z 轴 → 水平点.
    简化: 用 z 稳定性 + 局部 z 方差判断 (更快, 无 kNN).
    """
    # 用网格化: 0.3m 网格内, z 方差小 → 水平面
    from collections import defaultdict
    import numpy as np
    cell = 0.3
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    gx = np.floor((pts[:, 0] - x0) / cell).astype(int)
    gy = np.floor((pts[:, 1] - y0) / cell).astype(int)
    cells = defaultdict(list)
    for i in range(len(pts)):
        cells[(gx[i], gy[i])].append(i)
    horiz = np.zeros(len(pts), dtype=bool)
    for (cx, cy), idxs in cells.items():
        if len(idxs) < 5:
            continue
        zs = pts[idxs, 2]
        z_var = zs.var()
        z_mean = zs.mean()
        # 水平面: z 方差小 (<0.02m²), 且高于地面 (z_ground + 0.3)
        if z_var < 0.02 and (z_mean - z_ground) > 0.3:
            horiz[idxs] = True
    return horiz


def detect_truck(pts, params=None):
    P = {
        "voxel_m": 0.10,
        "ground_thresh": 0.2,
        "min_len_m": 6.0,
        "max_len_m": 22.0,
        "min_width_m": 1.8,
        "max_width_m": 4.5,
        "min_ratio": 2.5,
        "cargo_min_z": 0.2,
        "cargo_max_z": 5.0,
        "min_plane_pts": 500,
    }
    P.update(params or {})

    # 1. 下采样
    ds = downsample(pts, P["voxel_m"])
    print(f"[1] 下采样: {len(ds):,} pts ({P['voxel_m']}m)")

    # 2. 地面
    hist, edges = np.histogram(ds[:, 2], bins=60)
    z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2
    print(f"[2] 地面 z = {z_ground:.2f}m")
    off = ds[np.abs(ds[:, 2] - z_ground) > P["ground_thresh"]]
    off_low = off[off[:, 2] < 8.0]
    print(f"    离地<8m: {len(off_low):,}")

    # 3. 水平平面点 (车厢底)
    print("[3] 检测水平平面点...")
    horiz = horizontal_plane_points(off_low, z_ground)
    plane_pts = off_low[horiz]
    print(f"    水平平面点: {len(plane_pts):,}")

    # 4. 水平点聚类 → 车厢底长条
    from sklearn.cluster import DBSCAN
    if len(plane_pts) < P["min_plane_pts"]:
        print("[!] 水平平面点太少")
        return {"truck_found": False}
    labels = DBSCAN(eps=0.5, min_samples=30, n_jobs=-1).fit_predict(plane_pts[:, :2])
    print(f"    水平平面聚类: {labels.max()+1} 个")

    trucks = []
    for lb in range(labels.max() + 1):
        m = labels == lb
        c = plane_pts[m]
        if len(c) < P["min_plane_pts"]:
            continue
        Lx = c[:, 0].max() - c[:, 0].min()
        Ly = c[:, 1].max() - c[:, 1].min()
        L, W = max(Lx, Ly), min(Lx, Ly)
        ratio = L / max(W, 0.1)
        # 车厢底: 长条平面
        if (P["min_len_m"] < L < P["max_len_m"]
                and P["min_width_m"] < W < P["max_width_m"]
                and ratio > P["min_ratio"]):
            z_floor = c[:, 2].mean()
            # 车厢底中心 + 方向
            if Lx > Ly:
                cx, cy = c[:, 0].mean(), c[:, 1].mean()
                theta = 0  # 沿 x
            else:
                cx, cy = c[:, 1].mean(), c[:, 0].mean()
                theta = np.pi / 2
            trucks.append({
                "id": f"truck{len(trucks)+1}",
                "bbox": [c[:,0].min(), c[:,0].max(), c[:,1].min(), c[:,1].max(),
                         c[:,2].min(), c[:,2].max()],
                "center": [float(cx), float(cy)],
                "length_m": round(float(L), 2),
                "width_m": round(float(W), 2),
                "ratio": round(float(ratio), 2),
                "z_floor": round(float(z_floor), 2),
                "plane_pts": int(len(c)),
            })
            print(f"[4] 车厢底[{lb}]: {len(c):,}pts  L={L:.1f} W={W:.1f} "
                  f"ratio={ratio:.1f} z_floor={z_floor:.2f} @({cx:.1f},{cy:.1f})")

    if not trucks:
        print("[!] 未找到车厢底平面(货车)")
        return {"truck_found": False}

    # 5. 每个货车: 车厢底上方 = 货物
    results = []
    for t in trucks:
        bbox = t["bbox"]
        margin = 1.0
        in_box = ((off_low[:, 0] > bbox[0]-margin) & (off_low[:, 0] < bbox[1]+margin)
                  & (off_low[:, 1] > bbox[2]-margin) & (off_low[:, 1] < bbox[3]+margin)
                  & (off_low[:, 2] > t["z_floor"] + P["cargo_min_z"])
                  & (off_low[:, 2] < t["z_floor"] + P["cargo_max_z"]))
        cargo = off_low[in_box]
        print(f"[5] {t['id']} 货物(z>{t['z_floor']+P['cargo_min_z']:.2f}): {len(cargo):,}pts")
        t["cargo_pts"] = len(cargo)
        t["cargo_bbox"] = ([cargo[:,0].min(), cargo[:,0].max(),
                            cargo[:,1].min(), cargo[:,1].max(),
                            cargo[:,2].min(), cargo[:,2].max()]
                           if len(cargo) else None)
        results.append(t)

    return {"truck_found": True, "trucks": results,
            "z_ground": round(float(z_ground), 2),
            "plane_pts_total": int(len(plane_pts))}


def main():
    import sys
    las_in = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else r"C:\code\coding-test\measure_demo\output"
    print(f"=== 货车识别 v2 (车厢底平面法): {os.path.basename(las_in)} ===")
    pts = load_points(las_in)
    print(f"加载: {len(pts):,} pts")
    result = detect_truck(pts)
    jpath = os.path.join(out_dir, "detect_truck_v2_result.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果 -> {jpath}")


if __name__ == "__main__":
    main()
