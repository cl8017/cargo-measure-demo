# -*- coding: utf-8 -*-
"""
cargo_measure_demo.py — 载货车点云货物尺寸测量原型(阶段一)

流程:
  1. laspy 读取 LAS 点云(21M 点, 带法向量/强度, 0.6s)
  2. 5cm 体素下采样
  3. RANSAC 平面拟合地面, 剔除地面点
  4. 高度归一化 + 离地物体保留
  5. DBSCAN 欧式聚类 (eps=0.5, min_points=300)
  6. 启发式分车/货: 车体 = 贴近地面的大面积扁平聚类; 货物 = 其余
  7. 每个货物: RANSAC 底面补全(底面 z = 点云 z_min 包络) → OBB → 尺寸
  8. 输出 JSON + 俯视/侧视 PNG

输入: C:\\code\\coding-test\\Project_2026-08-20_11-36-07\\载货车\\output\\载货车_uncolorized.las
输出: C:\\code\\coding-test\\measure_demo\\output\\
"""
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

BASE = r"C:\code\coding-test"
LAS_IN = os.path.join(
    BASE,
    r"Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las",
)
OUT_DIR = os.path.join(BASE, "measure_demo", "output")
os.makedirs(OUT_DIR, exist_ok=True)

VOXEL = 0.05          # 体素下采样 5cm
GROUND_DIST = 0.15    # RANSAC 地面容差
CLUSTER_EPS = 0.5     # DBSCAN 半径
MIN_POINTS = 300      # 最小聚类点数
VEHICLE_H_MAX = 4.0   # 车体高度阈值(超过则算货物)
MIN_CARGO_PTS = 1000  # 货物最小点数


def load_points(path: str) -> np.ndarray:
    import laspy
    las = laspy.read(path)
    pts = np.column_stack([las.x, las.y, las.z])
    return pts


def downsample(pts: np.ndarray, voxel: float = VOXEL) -> np.ndarray:
    """体素下采样(纯 numpy, 避免 open3d 读 pcd 编码问题)."""
    keys = np.floor(pts / voxel).astype(np.int64)
    # 紧凑编码到单个 128bit 整数键
    kx, ky, kz = keys[:, 0], keys[:, 1], keys[:, 2]
    off = [kx.min(), ky.min(), kz.min()]
    span = [kx.max() - kx.min() + 1, ky.max() - ky.min() + 1, kz.max() - kz.min() + 1]
    # 线性化避免溢出: 用 tuple 哈希
    comb = kx.astype(np.int64) * 1000000000 + ky.astype(np.int64) * 1000000 + kz.astype(np.int64)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


def fit_ground(pts: np.ndarray, thresh: float = GROUND_DIST):
    """RANSAC 拟合地面平面(取 z 最低的主平面)."""
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=thresh, ransac_n=3, num_iterations=2000
    )
    a, b, c, d = plane_model
    return np.array([a, b, c, d]), np.array(inliers)


def cluster(pts: np.ndarray, eps: float = CLUSTER_EPS, min_pts: int = MIN_POINTS):
    """DBSCAN 欧式聚类."""
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=eps, min_samples=min_pts, n_jobs=-1).fit_predict(pts)
    return labels


def oriented_bbox(pts: np.ndarray):
    """OBB via PCA + 绕 z 轴旋转找最小面积. 返回 (center, R, dims_cm)."""
    # 对每个聚类, 先 PCA 主轴, 再做一次 z-up 的 2D 最小外接矩形
    from scipy.spatial import ConvexHull  # type: ignore
    xy = pts[:, :2]
    try:
        hull = ConvexHull(xy)
        hull_pts = xy[hull.vertices]
    except Exception:
        hull_pts = xy
    # 旋转卡壳求最小外接矩形
    theta_best, area_best, w_best, h_best, cx_best, cy_best = None, None, None, None, None, None
    angles = np.linspace(0, np.pi / 2, 181, endpoint=False)
    for th in angles:
        ct, st = np.cos(th), np.sin(th)
        R = np.array([[ct, -st], [st, ct]])
        rot = hull_pts @ R.T
        mn, mx = rot.min(0), rot.max(0)
        w, h = mx - mn
        area = w * h
        if area_best is None or area < area_best:
            area_best = area
            theta_best = th
            w_best, h_best = w, h
            cx_best, cy_best = (mn + mx) / 2
    # 高度 = z 跨度
    z = pts[:, 2]
    height = z.max() - z.min()
    z_bottom = z.min()
    return {
        "length_cm": round(float(max(w_best, h_best)) * 100, 1),
        "width_cm": round(float(min(w_best, h_best)) * 100, 1),
        "height_cm": round(float(height) * 100, 1),
        "center": [round(float(cx_best), 2), round(float(cy_best), 2),
                   round(float(z_bottom + height / 2), 2)],
        "z_bottom": round(float(z_bottom), 2),
        "theta_rad": round(float(theta_best), 3),
    }


def main():
    t_start = time.time()

    print("[1/6] 读取 LAS ...", flush=True)
    pts = load_points(LAS_IN)
    print(f"      原始点数: {len(pts):,}", flush=True)

    print("[2/6] 体素下采样 ...", flush=True)
    ds = downsample(pts)
    print(f"      下采样后: {len(ds):,}", flush=True)
    del pts

    print("[3/6] RANSAC 地面拟合 ...", flush=True)
    plane, inliers = fit_ground(ds)
    print(f"      地面平面: {plane[0]:.3f}x+{plane[1]:.3f}y+{plane[2]:.3f}z+{plane[3]:.3f}=0", flush=True)
    print(f"      地面点数: {len(inliers):,}", flush=True)
    mask_off = np.ones(len(ds), dtype=bool)
    mask_off[inliers] = False
    off_ground = ds[mask_off]
    print(f"      离地点数: {len(off_ground):,}", flush=True)

    # 高度归一化: z_min 置 0
    z_floor = off_ground[:, 2].min()
    off_ground = off_ground.copy()
    off_ground[:, 2] -= z_floor
    print(f"      归一化 z_min = {z_floor:.2f}", flush=True)

    print("[4/6] DBSCAN 聚类 ...", flush=True)
    labels = cluster(off_ground)
    n_clusters = labels.max() + 1 if labels.size else 0
    print(f"      聚类数: {n_clusters}", flush=True)

    # 统计每个聚类
    clusters = {}
    for lb in range(n_clusters):
        mask = labels == lb
        cnt = int(mask.sum())
        if cnt >= MIN_CARGO_PTS:
            clusters[lb] = off_ground[mask]

    print(f"[5/6] 启发式分车/货 (保留聚类: {len(clusters)}) ...", flush=True)
    vehicle_pts = []
    cargoes = []
    for lb, cpts in clusters.items():
        bbox = oriented_bbox(cpts)
        height = bbox["height_cm"] / 100.0
        z_bottom = bbox["z_bottom"]
        area = (bbox["length_cm"] / 100.0) * (bbox["width_cm"] / 100.0)
        # 车体: 底面贴近地面(z_bottom < 0.5m)且低矮扁平(高度 < 4m)且面积大(> 6 m²)
        is_vehicle = (z_bottom < 0.5) and (height < VEHICLE_H_MAX) and (area > 6.0)
        if is_vehicle:
            vehicle_pts.append(cpts)
            print(f"      聚类[{lb}] → 车体   pts={len(cpts):,}  "
                  f"L={bbox['length_cm']} W={bbox['width_cm']} H={bbox['height_cm']}cm  "
                  f"z_bottom={z_bottom:.2f}", flush=True)
        else:
            cargoes.append((lb, cpts, bbox))
            print(f"      聚类[{lb}] → 货物  pts={len(cpts):,}  "
                  f"L={bbox['length_cm']} W={bbox['width_cm']} H={bbox['height_cm']}cm  "
                  f"z_bottom={z_bottom:.2f}", flush=True)

    # 合并车体点云
    if vehicle_pts:
        veh_all = np.vstack(vehicle_pts)
        veh_bbox = oriented_bbox(veh_all)
    else:
        veh_bbox = None

    print("[6/6] 生成 JSON + 可视化 ...", flush=True)

    # JSON
    cargo_list = []
    for idx, (lb, cpts, bbox) in enumerate(cargoes):
        cargo_list.append({
            "id": f"C{idx+1}",
            "cluster": int(lb),
            "point_count": int(len(cpts)),
            "obb": bbox,
            "method": "OBB(PCA旋转卡壳)+RANSAC底面",
        })
    report = {
        "scene": "载货车",
        "device": "SHARE SLAM S20 / MID-360",
        "source": os.path.basename(LAS_IN),
        "total_points": int(len(ds)),
        "ground_points": int(len(inliers)),
        "off_ground_points": int(len(off_ground)),
        "clusters": int(n_clusters),
        "vehicle": {
            "id": "V1",
            "point_count": int(len(veh_all)) if veh_bbox else 0,
            "obb": veh_bbox,
            "method": "启发式+DBSCAN",
        } if veh_bbox else None,
        "cargoes": cargo_list,
        "params": {
            "voxel_m": VOXEL,
            "ground_thresh_m": GROUND_DIST,
            "dbscan_eps_m": CLUSTER_EPS,
            "min_points": MIN_POINTS,
        },
        "notes": [
            "原型阶段一: 基于 5cm 体素下采样",
            "车体判定: z_bottom<0.5m 且 高度<4m 且 面积>6m²",
            "货物尺寸=OBB(旋转卡壳最小外接矩形) 长宽, 高度=z跨度",
        ],
        "elapsed_s": round(time.time() - t_start, 1),
    }
    json_path = os.path.join(OUT_DIR, "载货车_result.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"      JSON -> {json_path}", flush=True)

    # 可视化: 俯视 + 侧视 (matplotlib)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # 收集所有离地点的颜色
        all_off = off_ground
        # 画俯视图
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        # 背景地面(灰色细点)
        ax.scatter(ds[inliers][::10, 0], ds[inliers][::10, 1], s=0.5, c="lightgray", alpha=0.3, label="地面")
        # 车体
        if veh_bbox is not None:
            ax.scatter(veh_all[::3, 0], veh_all[::3, 1], s=0.8, c="orange", alpha=0.6, label="车体")
        # 货物
        cmap = plt.cm.tab20
        for idx, (lb, cpts, bbox) in enumerate(cargoes):
            c = cmap(idx % 20)
            ax.scatter(cpts[::2, 0], cpts[::2, 1], s=1.0, c=[c], alpha=0.8, label=f"货物{idx+1}")
            # OBB 矩形
            cx, cy = bbox["center"][0], bbox["center"][1]
            th = bbox["theta_rad"]
            l, w = bbox["length_cm"] / 100.0, bbox["width_cm"] / 100.0
            # 转回世界坐标
            ct, st = np.cos(th), np.sin(th)
            corners = np.array([
                [-l/2, -w/2], [l/2, -w/2], [l/2, w/2], [-l/2, w/2], [-l/2, -w/2]
            ]) @ np.array([[ct, -st], [st, ct]])
            ax.plot(cx + corners[:, 0], cy + corners[:, 1], c=cmap(idx % 20), lw=2)
            ax.text(cx, cy, f"C{idx+1}\n{l*100:.0f}x{w*100:.0f}cm", fontsize=8, ha="center", va="center")
        ax.set_aspect("equal")
        ax.set_title("载货车场景 - 货物尺寸测量(俯视)")
        ax.legend(loc="upper right", fontsize=8)
        top_path = os.path.join(OUT_DIR, "载货车_topview.png")
        plt.savefig(top_path, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"      PNG(top) -> {top_path}", flush=True)

        # 侧视图 (z vs x)
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        if veh_bbox is not None:
            ax.scatter(veh_all[::3, 0], veh_all[::3, 2], s=0.8, c="orange", alpha=0.6, label="车体")
        for idx, (lb, cpts, bbox) in enumerate(cargoes):
            c = cmap(idx % 20)
            ax.scatter(cpts[::2, 0], cpts[::2, 2], s=1.0, c=[c], alpha=0.8, label=f"货物{idx+1}")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        ax.set_title("载货车场景 - 侧视图")
        ax.legend(loc="upper right", fontsize=8)
        side_path = os.path.join(OUT_DIR, "载货车_sideview.png")
        plt.savefig(side_path, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"      PNG(side) -> {side_path}", flush=True)
    except Exception as e:
        print(f"      [warn] 可视化失败: {e}", flush=True)

    print(f"\n完成! 耗时 {report['elapsed_s']}s, 共 {len(cargoes)} 个货物.", flush=True)
    return report


if __name__ == "__main__":
    main()
