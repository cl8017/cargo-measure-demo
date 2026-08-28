# -*- coding: utf-8 -*-
"""
cargo_v2.py — 载货车点云货物测量 v2 (车体锚定法)

v1 的教训: 场景里除了载货车还有货堆/设备/环境, 纯聚类把一堆东西切成 42 块。
v2 策略:
  1. 读 las + 下采样(同 v1)
  2. RANSAC 地面剔除
  3. **识别"车体"**: 载货车是停在场内的大型车辆, 用"贴近地面 + 规则长方体形态 + 尺寸合理(长 6-18m 宽 2-3m)"找
     - 通过"沿地面的长条点云"找车: 在 0-4m 高度带, 用 DBSCAN 聚类, 找长度>6m 且长宽比>2.5 的候选
  4. **车体上方 0-3m 空间**内, 用更小 eps 聚类 → 这就是"车上货物"
  5. 对每个车上货物: OBB 测量
  6. 输出 JSON + 可视化

目标: 找到载货车上的货物, 而不是全场所有物体。
"""
import json
import os
import time

import numpy as np

BASE = r"C:\code\coding-test"
LAS_IN = os.path.join(
    BASE,
    r"Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las",
)
OUT_DIR = os.path.join(BASE, "measure_demo", "output")
os.makedirs(OUT_DIR, exist_ok=True)

VOXEL = 0.05
GROUND_DIST = 0.15


def load_points(path):
    import laspy
    las = laspy.read(path)
    return np.column_stack([las.x, las.y, las.z])


def downsample(pts, voxel=VOXEL):
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


def min_bbox_2d(xy):
    """旋转卡壳最小外接矩形, 返回 (cx, cy, theta, w, h, area)."""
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
    print("[1] 读取 LAS ...", flush=True)
    pts = load_points(LAS_IN)
    print(f"     {len(pts):,} pts", flush=True)

    print("[2] 下采样 ...", flush=True)
    ds = downsample(pts)
    print(f"     {len(ds):,} pts (5cm)", flush=True)
    del pts

    print("[3] 地面剔除 ...", flush=True)
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(ds.astype(np.float64))
    plane, inliers = pcd.segment_plane(distance_threshold=GROUND_DIST, ransac_n=3,
                                       num_iterations=2000)
    mask = np.ones(len(ds), dtype=bool)
    mask[inliers] = False
    off = ds[mask]
    print(f"     地面={len(inliers):,} 离地={len(off):,}", flush=True)

    # 高度归一化
    zfloor = off[:, 2].min()
    off = off.copy()
    off[:, 2] -= zfloor
    print(f"     z_min={zfloor:.2f}", flush=True)

    print("[4] 找车体(0-4m 高度带的长条) ...", flush=True)
    from sklearn.cluster import DBSCAN
    # 稀疏采样到 ~200k 点做粗聚类(找车不需要全精度)
    low = off[off[:, 2] < 4.0]
    rng = np.random.RandomState(42)
    sub = low[rng.choice(len(low), min(200000, len(low)), replace=False)]
    labels = DBSCAN(eps=0.8, min_samples=50, n_jobs=-1).fit_predict(sub[:, :2])
    vehicles = []
    for lb in range(labels.max() + 1):
        m = labels == lb
        pts_lb = sub[m]
        if len(pts_lb) < 2000:
            continue
        cx, cy, th, w, h, area = min_bbox_2d(pts_lb[:, :2])
        L, W = max(w, h), min(w, h)
        ratio = L / max(W, 1e-6)
        zc = pts_lb[:, 2]
        if L > 5.0 and ratio > 2.0:  # 长条 = 车辆
            vehicles.append({
                "pts": pts_lb, "center": (cx, cy), "theta": th,
                "L": L, "W": W, "z_range": (zc.min(), zc.max()),
                "z_center": zc.min() + (zc.max() - zc.min()) / 2,
                "height": zc.max() - zc.min(),
            })
            print(f"     车体[{lb}]: {len(pts_lb):,}pts  L={L:.1f}m W={W:.1f}m "
                  f"H={zc.max()-zc.min():.2f}m  ratio={ratio:.1f}", flush=True)
    print(f"     找到 {len(vehicles)} 辆车", flush=True)

    if not vehicles:
        print("!! 未找到车体, 退出", flush=True)
        return

    print("[5] 车上货物分割 ...", flush=True)
    all_cargoes = []
    for vi, veh in enumerate(vehicles):
        cx, cy, th = veh["center"][0], veh["center"][1], veh["theta"]
        L, W = veh["L"], veh["W"]
        z_top = veh["z_range"][1]
        # 车体上方 0.1m ~ 车高*3 的空间, 且在车体水平范围内(外扩 1m)
        margin = 1.0
        # 转车体坐标系
        ct, st = np.cos(th), np.sin(th)
        R = np.array([[ct, st], [-st, ct]])  # world->vehicle
        dxy = off[:, :2] - np.array([cx, cy])
        loc = dxy @ R.T
        cond_x = (loc[:, 0] > -W / 2 - margin) & (loc[:, 0] < W / 2 + margin)
        cond_y = (loc[:, 1] > -L / 2 - margin) & (loc[:, 1] < L / 2 + margin)
        cond_z = (off[:, 2] > z_top - 0.1) & (off[:, 2] < z_top + 8.0)
        cargo_mask = cond_x & cond_y & cond_z
        cargo_pts = off[cargo_mask]
        print(f"     车{vi+1} 上方候选: {len(cargo_pts):,} pts", flush=True)
        if len(cargo_pts) < 1000:
            continue
        # 小 eps 聚类分货物
        clabels = DBSCAN(eps=0.4, min_samples=200, n_jobs=-1).fit_predict(cargo_pts)
        for lb in range(clabels.max() + 1):
            m = clabels == lb
            cpts = cargo_pts[m]
            if len(cpts) < 500:
                continue
            # OBB 测量
            c2d = min_bbox_2d(cpts[:, :2])
            ccx, ccy, cth, cw, ch, _ = c2d
            Lc, Wc = max(cw, ch), min(cw, ch)
            Hc = cpts[:, 2].max() - cpts[:, 2].min()
            # 高度合理的货物 (0.5m ~ 6m)
            if Hc < 0.3 or Hc > 6.0:
                continue
            all_cargoes.append({
                "id": f"V{vi+1}C{lb+1}",
                "vehicle": vi + 1,
                "point_count": int(len(cpts)),
                "length_cm": round(Lc * 100, 1),
                "width_cm": round(Wc * 100, 1),
                "height_cm": round(Hc * 100, 1),
                "center": [round(float(ccx), 2), round(float(ccy), 2),
                           round(float(cpts[:, 2].min() + Hc / 2), 2)],
                "z_bottom": round(float(cpts[:, 2].min()), 2),
            })
            print(f"     货物 {all_cargoes[-1]['id']}: pts={len(cpts):,}  "
                  f"L={Lc*100:.0f} W={Wc*100:.0f} H={Hc*100:.0f}cm "
                  f"z_bottom={cpts[:,2].min():.2f}", flush=True)

    print("[6] 输出 ...", flush=True)
    report = {
        "scene": "载货车",
        "device": "SHARE SLAM S20 / MID-360",
        "source": os.path.basename(LAS_IN),
        "total_points": len(ds),
        "ground_points": len(inliers),
        "off_ground_points": len(off),
        "vehicles": [{
            "id": f"V{i+1}",
            "point_count": len(v["pts"]),
            "length_m": round(v["L"], 2),
            "width_m": round(v["W"], 2),
            "height_m": round(v["height"], 2),
            "center": [round(v["center"][0], 2), round(v["center"][1], 2)],
        } for i, v in enumerate(vehicles)],
        "cargoes": all_cargoes,
        "method": "v2-车体锚定: 地面剔除→0-4m长条找车→车上方小eps聚类",
        "notes": [
            "v2 修复 v1 把全场切成42块的误判: 先锁定车体, 再在车上方找货物",
            "货物尺寸=OBB(旋转卡壳) 长宽, 高度=z跨度(未补底面, 底面即车斗底/货底)",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json_path = os.path.join(OUT_DIR, "载货车_result_v2.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"     JSON -> {json_path}", flush=True)
    print(f"\n完成! {len(all_cargoes)} 个货物, 耗时 {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
