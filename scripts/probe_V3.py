# -*- coding: utf-8 -*-
"""probe_V3.py — 聚焦 V3(唯一形态干净的载货车), 分析它拉的货物.
V3 中心(2.5,-21.4), bbox ~5.7x19m, 车体 z 1.0-4.5m.
在其上方空间(4.5-12m)找货物聚类."""
import json
import os
import numpy as np

BASE = r"C:\code\coding-test"
LAS_IN = os.path.join(BASE, r"Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las")
OUT_DIR = os.path.join(BASE, "measure_demo", "output")


def load_points(path):
    import laspy
    las = laspy.read(path)
    return np.column_stack([las.x, las.y, las.z])


def min_bbox_2d(xy):
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(xy)
        hp = xy[hull.vertices]
    except Exception:
        hp = xy
    best = None
    for th in np.linspace(0, np.pi / 2, 181, endpoint=False):
        ct, st = np.cos(th), np.sin(th)
        rot = hp @ np.array([[ct, -st], [st, ct]])
        mn, mx = rot.min(0), rot.max(0)
        w, h = mx - mn
        area = w * h
        if best is None or area < best[4]:
            center_rot = (mn + mx) / 2
            center_world = center_rot @ np.array([[ct, st], [-st, ct]])
            best = (center_world[0], center_world[1], th, w, h, area)
    return best


def main():
    pts = load_points(LAS_IN)
    comb = (np.floor(pts / 0.05).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    ds = pts[idx]

    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(ds.astype(np.float64))
    _, inliers = pcd.segment_plane(distance_threshold=0.15, ransac_n=3, num_iterations=2000)
    mask = np.ones(len(ds), dtype=bool)
    mask[inliers] = False
    off = ds[mask]
    off = off.copy()
    off[:, 2] -= off[:, 2].min()

    # V3 中心(2.5,-21.4), bbox 5.7x19m
    cx, cy = 2.5, -21.4
    hW, hL = 3.0, 9.5  # 半宽3m 半长9.5m(覆盖19m车)
    # 取车体+上方: z 从 0 到 14m
    in_bbox = (np.abs(off[:, 0] - cx) < hW) & (np.abs(off[:, 1] - cy) < hL)
    vpts = off[in_bbox]
    print(f"V3 范围点数: {len(vpts):,}")
    z = vpts[:, 2]
    print(f"z: {z.min():.2f} ~ {z.max():.2f}")

    # 货物 = z > 4.5m(车顶以上) 的点
    cargo_mask = vpts[:, 2] > 4.5
    cargo = vpts[cargo_mask]
    print(f"车顶以上(>4.5m): {len(cargo):,} pts")

    if len(cargo) < 200:
        print("!! V3 上方几乎没有货物点 — 车可能空载或货物已卸")
        return

    # 聚类货物
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=0.5, min_samples=100, n_jobs=-1).fit_predict(cargo)
    n = labels.max() + 1
    print(f"货物聚类: {n} 个")
    for lb in range(n):
        m = labels == lb
        c = cargo[m]
        if len(c) < 200:
            continue
        b = min_bbox_2d(c[:, :2])
        L, W = max(b[3], b[4]), min(b[3], b[4])
        H = c[:, 2].max() - c[:, 2].min()
        print(f"  货物[{lb}]: pts={len(c):,}  L={L*100:.0f} W={W*100:.0f} H={H*100:.0f}cm  "
              f"z_bottom={c[:,2].min():.2f} 中心=({b[0]:.2f},{b[1]:.2f})")

    # 三维可视化: 把 V3 及其货物导出为 ply 供交互查看
    out_ply = os.path.join(OUT_DIR, "V3_载货车.obj")
    # 保存整块点云
    import open3d
    pcd2 = open3d.geometry.PointCloud()
    pcd2.points = open3d.utility.Vector3dVector(vpts.astype(np.float64))
    open3d.io.write_point_cloud(os.path.join(OUT_DIR, "V3_载货车点云.ply"), pcd2)
    print(f"\nV3 点云已导出: {os.path.join(OUT_DIR, 'V3_载货车点云.ply')}")


if __name__ == "__main__":
    main()
