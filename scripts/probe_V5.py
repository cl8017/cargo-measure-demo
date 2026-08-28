# -*- coding: utf-8 -*-
"""probe_V5.py — 精查 V5(唯一干净载货车)的车上货物.
V5 中心(2.5,-21.4), L=16.1m W=2.8m, 车体z=1.53, z_max=4.01.
车上 3 个 1.3x1.2x1.9m 小箱体 — 验证它们是否真是车斗里的货."""
import os
import numpy as np
import open3d as o3d

BASE = r"C:\code\coding-test"
LAS_IN = os.path.join(BASE, r"Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las")
OUT = os.path.join(BASE, "measure_demo", "output")


def load_points(path):
    import laspy
    las = laspy.read(path)
    return np.column_stack([las.x, las.y, las.z])


def main():
    pts = load_points(LAS_IN)
    comb = (np.floor(pts / 0.05).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    ds = pts[idx]

    # 地面剔除
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(ds.astype(np.float64))
    _, inliers = pcd.segment_plane(distance_threshold=0.15, ransac_n=3, num_iterations=2000)
    mask = np.ones(len(ds), dtype=bool)
    mask[inliers] = False
    off = ds[mask]
    off = off.copy()
    off[:, 2] -= off[:, 2].min()

    # V5: 中心(2.5,-21.4), 半宽1.4+1, 半长8+1.5
    cx, cy = 2.5, -21.4
    hW, hL = 2.6, 9.5
    in_b = (np.abs(off[:, 0] - cx) < hW) & (np.abs(off[:, 1] - cy) < hL)
    v = off[in_b]
    print(f"V5 bbox 内点数: {len(v):,}")
    print(f"z: {v[:,2].min():.2f} ~ {v[:,2].max():.2f}")

    # 分带
    z = v[:, 2]
    hist, edges = np.histogram(z, bins=15, range=(0, 8))
    print("\nz 直方图:")
    for h, e1, e2 in zip(hist, edges[:-1], edges[1:]):
        pct = h / len(v) * 100
        if pct > 1:
            print(f"  z {e1:.2f}-{e2:.2f}: {pct:5.1f}%")

    # 车上货物 = z 1.8-4.5m
    cargo = v[(v[:, 2] > 1.8) & (v[:, 2] < 4.5)]
    print(f"\n车斗货物带(1.8-4.5m): {len(cargo):,} pts")

    if len(cargo) > 200:
        from sklearn.cluster import DBSCAN
        labels = DBSCAN(eps=0.4, min_samples=50, n_jobs=-1).fit_predict(cargo)
        print(f"货物聚类数: {labels.max()+1}")
        # 每个聚类的 bbox
        for lb in range(labels.max()+1):
            m = labels == lb
            c = cargo[m]
            if len(c) < 100:
                continue
            mn = c.min(0)
            mx = c.max(0)
            print(f"  聚类[{lb}]: pts={len(c):,} "
                  f"bbox L={mx[0]-mn[0]:.2f} W={mx[1]-mn[1]:.2f} H={mx[2]-mn[2]:.2f} m "
                  f"中心=({(mx[0]+mn[0])/2:.2f},{(mx[1]+mn[1])/2:.2f}) "
                  f"z_bottom={mn[2]:.2f}")

    # 导出 V5 点云(含货物)供 3D 查看
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(v.astype(np.float64))
    o3d.io.write_point_cloud(os.path.join(OUT, "V5_载货车3D.ply"), pcd2)
    print(f"\n导出: {os.path.join(OUT, 'V5_载货车3D.ply')} ({len(v):,} pts)")


if __name__ == "__main__":
    main()
