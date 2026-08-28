# -*- coding: utf-8 -*-
"""visualize_v2.py — v2 结果可视化: 俯视 + 侧视, 车/货用不同颜色 + OBB 框."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 使用系统中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

BASE = r"C:\code\coding-test"
LAS_IN = os.path.join(BASE, r"Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las")
OUT_DIR = os.path.join(BASE, "measure_demo", "output")


def load_points(path):
    import laspy
    las = laspy.read(path)
    return np.column_stack([las.x, las.y, las.z])


def downsample(pts, voxel=0.05):
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


def main():
    pts = downsample(load_points(LAS_IN))
    print(f"点云: {len(pts):,} pts (5cm)")

    # 地面剔除
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    _, inliers = pcd.segment_plane(distance_threshold=0.15, ransac_n=3, num_iterations=2000)
    mask = np.ones(len(pts), dtype=bool)
    mask[inliers] = False
    off = pts[mask]
    off = off.copy()
    zfloor = off[:, 2].min()
    off[:, 2] -= zfloor
    print(f"离地: {len(off):,} pts, zfloor={zfloor:.2f}")

    # 读 v2 json
    with open(os.path.join(OUT_DIR, "载货车_result_v2.json"), "r", encoding="utf-8") as f:
        report = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 11))

    # ===== 俯视图 =====
    ax = ax1
    # 背景(轻量展示)
    ax.scatter(off[::5, 0], off[::5, 1], s=0.3, c="lightgray", alpha=0.15, label="环境")
    cmap = plt.cm.tab20
    for i, v in enumerate(report["vehicles"]):
        c = "orange"
        # 车体中心画个点
        ax.scatter(v["center"][0], v["center"][1], marker="x", c=c, s=120, lw=3)
        # 车体矩形(朝向未知, 画近似框)
        L, W = v["length_m"], v["width_m"]
        cx, cy = v["center"]
        ax.add_patch(plt.Rectangle((cx - W/2, cy - L/2), W, L, fill=False,
                                   edgecolor=c, lw=2, alpha=0.8))
        ax.text(cx, cy + L/2 + 1, f"V{i+1} ({L:.1f}x{W:.1f}m)", fontsize=10, ha="center", c=c)
    for j, cg in enumerate(report["cargoes"]):
        col = cmap(j % 20)
        # 用 OBB 中心画
        cx, cy = cg["center"][0], cg["center"][1]
        L, W, H = cg["length_cm"]/100, cg["width_cm"]/100, cg["height_cm"]/100
        ax.add_patch(plt.Rectangle((cx - W/2, cy - L/2), W, L, fill=False,
                                   edgecolor=col, lw=2))
        ax.text(cx, cy, cg["id"], fontsize=7, ha="center", va="center", c=col)
    ax.set_aspect("equal")
    ax.set_title("俯视图: 车辆(橙) + 货物(彩色)")
    ax.legend()

    # ===== 侧视图 =====
    ax = ax2
    ax.scatter(off[::5, 0], off[::5, 2], s=0.3, c="lightgray", alpha=0.15, label="环境")
    for j, cg in enumerate(report["cargoes"]):
        col = cmap(j % 20)
        cx, cy = cg["center"][0], cg["center"][1]
        zb, H = cg["z_bottom"], cg["height_cm"]/100
        # 侧视用 x 和 z
        w = cg["length_cm"]/100
        ax.add_patch(plt.Rectangle((cx - w/2, zb), w, H, fill=False, edgecolor=col, lw=2))
        ax.text(cx, zb + H + 0.3, cg["id"], fontsize=7, ha="center", c=col)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title("侧视图: 货物高度位置")
    ax.legend()

    out = os.path.join(OUT_DIR, "载货车_v2_overview.png")
    plt.savefig(out, dpi=110, bbox_inches="tight")
    print(f"保存 -> {out}")


if __name__ == "__main__":
    main()
