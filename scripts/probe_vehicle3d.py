# -*- coding: utf-8 -*-
"""probe_vehicle3d.py — 对 v2 找到的每辆车, 提取其三维点云切块, 分析真实形态.
目的: 确认 5 辆'车'到底是什么, 货物底高为何异常."""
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


def main():
    pts = load_points(LAS_IN)
    # 下采样
    comb = (np.floor(pts / 0.05).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    ds = pts[idx]

    # 地面剔除
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(ds.astype(np.float64))
    _, inliers = pcd.segment_plane(distance_threshold=0.15, ransac_n=3, num_iterations=2000)
    mask = np.ones(len(ds), dtype=bool)
    mask[inliers] = False
    off = ds[mask]
    off = off.copy()
    zfloor = off[:, 2].min()
    off[:, 2] -= zfloor

    with open(os.path.join(OUT_DIR, "载货车_result_v2.json"), "r", encoding="utf-8") as f:
        r = json.load(f)

    # 对每辆车: 取车体坐标范围内的所有离地点, 按 z 直方图分析
    for v in r["vehicles"]:
        cx, cy = v["center"]
        hL, hW = v["length_m"] / 2 + 1.5, v["width_m"] / 2 + 1.5
        in_bbox = (np.abs(off[:, 0] - cx) < hW) & (np.abs(off[:, 1] - cy) < hL)
        vpts = off[in_bbox]
        print(f"\n=== V{v['id'][1:]} 中心({cx:.1f},{cy:.1f}) bbox {hW*2:.1f}x{hL*2:.1f}m === ")
        print(f"  范围内点数: {len(vpts):,}")
        if len(vpts) < 100:
            continue
        # z 直方图
        z = vpts[:, 2]
        hist, edges = np.histogram(z, bins=8, range=(z.min(), z.max()))
        print(f"  z范围: {z.min():.2f} ~ {z.max():.2f} (H={z.max()-z.min():.2f}m)")
        # 找主要质量集中带
        for h, e1, e2 in zip(hist, edges[:-1], edges[1:]):
            pct = h / len(vpts) * 100
            bar = '#' * int(pct / 2)
            if pct > 3:
                print(f"    z {e1:5.2f}-{e2:5.2f}: {pct:5.1f}%  {bar}")
        # 质量中心
        print(f"  质量中心z: {np.average(z, weights=np.ones(len(z))):.2f}m")


if __name__ == "__main__":
    main()
