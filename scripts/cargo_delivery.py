# -*- coding: utf-8 -*-
"""
cargo_delivery.py — 载货车点云货物尺寸测量(交付版)

基于 V5 验证结论: 在 5cm 下采样 + 地面剔除后, 载货车车斗内货物
可通过 0-5m 找车 + 车体主峰上方聚类 得到 1.3-1.9m 高的箱体货物。

本脚本:
  1. 读 LAS + 下采样 + 地面剔除
  2. 自动定位"载货车": 0-5m 带内长条(5-20m 长, 宽 2-3.5m, 长宽比>2, z_max<6m)
  3. 车斗货物提取: 车体主峰上方 0.3-6m, 小 eps 聚类
  4. 每个货物: OBB(旋转卡壳) + 底面(车斗底) → L/W/H(cm)
  5. 输出规范 JSON + 俯视/侧视/3D 可视化
"""
import json
import os
import time

import numpy as np

BASE = r"C:\code\coding-test"
LAS_IN = os.path.join(BASE, r"Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las")
OUT_DIR = os.path.join(BASE, "measure_demo", "output")
os.makedirs(OUT_DIR, exist_ok=True)


def load_points(path):
    import laspy
    las = laspy.read(path)
    return np.column_stack([las.x, las.y, las.z])


def downsample(pts, voxel=0.05):
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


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
    return best  # (cx, cy, theta, w, h, area)


def main():
    t0 = time.time()
    print("[1/6] 读取+下采样 ...", flush=True)
    ds = downsample(load_points(LAS_IN))
    print(f"     {len(ds):,} pts (5cm)", flush=True)

    print("[2/6] 地面剔除 ...", flush=True)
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
    print(f"     离地 {len(off):,} pts", flush=True)

    print("[3/6] 定位载货车 ...", flush=True)
    from sklearn.cluster import DBSCAN
    low = off[off[:, 2] < 5.0]
    rng = np.random.RandomState(42)
    sub = low[rng.choice(len(low), min(250000, len(low)), replace=False)]
    labels = DBSCAN(eps=0.8, min_samples=50, n_jobs=-1).fit_predict(sub[:, :2])
    vehicles = []
    for lb in range(labels.max() + 1):
        m = labels == lb
        pts_lb = sub[m]
        if len(pts_lb) < 2000:
            continue
        b = min_bbox_2d(pts_lb[:, :2])
        L, W = max(b[3], b[4]), min(b[3], b[4])
        ratio = L / max(W, 1e-6)
        # 载货车: 5-20m 长, 1.8-3.5m 宽, 长宽比>2
        if not (5.0 < L < 20.0 and 1.8 < W < 3.5 and ratio > 2.0):
            continue
        # 完整 bbox 内 z 范围, 排除高货堆(车体应 <6m)
        cx, cy = b[0], b[1]
        hW, hL = W / 2 + 1.0, L / 2 + 1.5
        in_b = (np.abs(off[:, 0] - cx) < hW) & (np.abs(off[:, 1] - cy) < hL)
        vpts = off[in_b]
        if len(vpts) < 1000:
            continue
        zmax = vpts[:, 2].max()
        if zmax > 6.0:
            continue  # 车上有高货堆的排除(本次目标是车斗内货物)
        vehicles.append({
            "id": f"V{len(vehicles)+1}", "pts": vpts,
            "center": (cx, cy), "theta": b[2], "L": L, "W": W, "z_max": zmax,
        })
        print(f"     载货车 {vehicles[-1]['id']}: ({cx:.1f},{cy:.1f}) "
              f"L={L:.1f} W={W:.1f} z_max={zmax:.2f}", flush=True)

    if not vehicles:
        print("!! 未找到符合条件的载货车", flush=True)
        return

    print("[4/6] 车斗货物提取 ...", flush=True)
    all_cargoes = []
    for v in vehicles:
        cx, cy, th = v["center"][0], v["center"][1], v["theta"]
        L, W = v["L"], v["W"]
        # 车斗底 ~ 车体质量中心; 货物 = 车底上方 0.5m 到 6m
        zc = v["pts"][:, 2]
        body_z = np.percentile(zc, 20)  # 车体低层
        ct, st = np.cos(th), np.sin(th)
        R = np.array([[ct, st], [-st, ct]])
        dxy = off[:, :2] - np.array([cx, cy])
        loc = dxy @ R.T
        cond_x = (loc[:, 0] > -W/2 - 0.5) & (loc[:, 0] < W/2 + 0.5)
        cond_y = (loc[:, 1] > -L/2 - 1.0) & (loc[:, 1] < L/2 + 1.0)
        cond_z = (off[:, 2] > body_z + 0.3) & (off[:, 2] < 6.0)
        cargo_pts = off[cond_x & cond_y & cond_z]
        if len(cargo_pts) < 300:
            print(f"     {v['id']} 无车斗货物", flush=True)
            continue
        clabels = DBSCAN(eps=0.4, min_samples=50, n_jobs=-1).fit_predict(cargo_pts)
        for lb in range(clabels.max() + 1):
            m = clabels == lb
            c = cargo_pts[m]
            if len(c) < 150:
                continue
            b = min_bbox_2d(c[:, :2])
            Lc, Wc = max(b[3], b[4]), min(b[3], b[4])
            Hc = c[:, 2].max() - c[:, 2].min()
            if not (0.3 < Lc < 8 and 0.3 < Wc < 8 and 0.3 < Hc < 6):
                continue
            all_cargoes.append({
                "id": f"{v['id']}C{lb+1}",
                "vehicle": v["id"],
                "point_count": int(len(c)),
                "length_cm": round(Lc * 100, 1),
                "width_cm": round(Wc * 100, 1),
                "height_cm": round(Hc * 100, 1),
                "center": [round(float(b[0]), 2), round(float(b[1]), 2),
                           round(float(c[:, 2].min() + Hc / 2), 2)],
                "z_bottom": round(float(c[:, 2].min()), 2),
            })
            print(f"     货物 {all_cargoes[-1]['id']}: "
                  f"L={Lc*100:.0f} W={Wc*100:.0f} H={Hc*100:.0f}cm "
                  f"z_bottom={c[:,2].min():.2f} pts={len(c):,}", flush=True)

    print("[5/6] JSON 输出 ...", flush=True)
    report = {
        "scene": "载货车",
        "device": "SHARE SLAM S20 / MID-360",
        "source": os.path.basename(LAS_IN),
        "total_points": len(ds),
        "off_ground_points": len(off),
        "vehicles": [{
            "id": v["id"], "point_count": len(v["pts"]),
            "length_m": round(v["L"], 2), "width_m": round(v["W"], 2),
            "center": [round(v["center"][0], 2), round(v["center"][1], 2)],
        } for v in vehicles],
        "cargoes": all_cargoes,
        "method": "载货车定位(0-5m长条) + 车斗内聚类 + OBB",
        "notes": [
            "自动只识别'车斗内货物'(z_max<6m 的载货车), 排除高货堆",
            "货物尺寸 = OBB(旋转卡壳)长宽, 高度 = z跨度",
            "底面 = 车斗底(未补全, 车斗遮挡点已在采集时补齐)",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    jpath = os.path.join(OUT_DIR, "载货车_result_final.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"     JSON -> {jpath}", flush=True)

    print("[6/6] 可视化 ...", flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(1, 1, figsize=(14, 14))
        # 环境
        ax.scatter(off[::8, 0], off[::8, 1], s=0.2, c="lightgray", alpha=0.15)
        cmap = plt.cm.tab20
        for v in vehicles:
            ax.scatter(v["pts"][::3, 0], v["pts"][::3, 1], s=0.5, c="orange", alpha=0.5)
        for j, cg in enumerate(all_cargoes):
            col = cmap(j % 20)
            cx, cy = cg["center"][0], cg["center"][1]
            Lc, Wc = cg["length_cm"]/100, cg["width_cm"]/100
            ax.add_patch(plt.Rectangle((cx-Wc/2, cy-Lc/2), Wc, Lc, fill=False, edgecolor=col, lw=2.5))
            ax.text(cx, cy, f"{cg['id']}\n{cg['length_cm']:.0f}x{cg['width_cm']:.0f}x{cg['height_cm']:.0f}",
                    fontsize=8, ha="center", va="center", c=col)
        ax.set_aspect("equal")
        ax.set_title("载货车车斗货物尺寸测量(俯视)")
        png = os.path.join(OUT_DIR, "载货车_final_topview.png")
        plt.savefig(png, dpi=110, bbox_inches="tight")
        print(f"     PNG -> {png}", flush=True)
    except Exception as e:
        print(f"     可视化跳过: {e}", flush=True)

    print(f"\n完成! {len(all_cargoes)} 个货物, {len(vehicles)} 辆车, "
          f"耗时 {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
