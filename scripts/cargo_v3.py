# -*- coding: utf-8 -*-
"""
cargo_v3.py — 载货车货物测量 v3 (多车+堆叠货物)

v2 的教训: 5 辆"车"里只有 V3 是空载载货车, 其余 4 辆 z 范围到 14m+,
是载货车 + 车上堆叠高货物。真正的"车上货物"底高可达 6-9m。

v3 策略:
  1. 地面剔除 + 下采样(同前)
  2. 0-5m 高度带找"车辆"(长条: L>5m 且 长宽比>2)
  3. 对每辆车: 车体上方(z > 车体质量中心 + 1m)聚类
     - 车体质量中心 z: 取该车 bbox 内 z 直方图的主峰(低峰 = 车体)
     - 上方空间聚类 = 车上货物
  4. 货物 OBB 测量(旋转卡壳)
  5. 输出 JSON + 可视化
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
    return best


def main():
    t0 = time.time()
    print("[1] 读取+下采样 ...", flush=True)
    pts = load_points(LAS_IN)
    ds = downsample(pts)
    del pts
    print(f"     {len(ds):,} pts (5cm)", flush=True)

    print("[2] 地面剔除 ...", flush=True)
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
    print(f"     离地 {len(off):,} pts, zfloor={zfloor:.2f}", flush=True)

    print("[3] 找车辆(0-5m 长条) ...", flush=True)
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
        if L > 5.0 and ratio > 2.0:
            # 车体 z 主峰: 用该车 bbox 内的全分辨率点求低峰
            cx, cy = b[0], b[1]
            hW, hL = W / 2 + 1.2, L / 2 + 1.5
            in_b = (np.abs(off[:, 0] - cx) < hW) & (np.abs(off[:, 1] - cy) < hL)
            vpts = off[in_b]
            if len(vpts) < 1000:
                continue
            zc = vpts[:, 2]
            # 车体高度: z 直方图主峰(低层段)
            hist, edges = np.histogram(zc, bins=20, range=(zc.min(), min(zc.max(), 8)))
            peak_bin = int(np.argmax(hist))
            body_z_peak = (edges[peak_bin] + edges[peak_bin + 1]) / 2
            vehicles.append({
                "id": f"V{len(vehicles)+1}", "pts": vpts,
                "center": (cx, cy), "theta": b[2],
                "L": L, "W": W, "body_z": body_z_peak,
                "z_max": zc.max(),
            })
            print(f"     车辆 {len(vehicles)}: 中心({cx:.1f},{cy:.1f}) "
                  f"L={L:.1f} W={W:.1f} 车体z峰={body_z_peak:.2f} z_max={zc.max():.2f}", flush=True)

    print(f"     共 {len(vehicles)} 辆车", flush=True)

    print("[4] 车上货物测量 ...", flush=True)
    all_cargoes = []
    for v in vehicles:
        cx, cy, th = v["center"][0], v["center"][1], v["theta"]
        L, W = v["L"], v["W"]
        body_z = v["body_z"]
        z_top = v["z_max"]
        # 货物 = 车体 z 峰上方 0.2m ~ 12m
        ct, st = np.cos(th), np.sin(th)
        R = np.array([[ct, st], [-st, ct]])
        dxy = off[:, :2] - np.array([cx, cy])
        loc = dxy @ R.T
        cond_x = (loc[:, 0] > -W / 2 - 1.0) & (loc[:, 0] < W / 2 + 1.0)
        cond_y = (loc[:, 1] > -L / 2 - 1.5) & (loc[:, 1] < L / 2 + 1.5)
        cond_z = (off[:, 2] > body_z + 0.3) & (off[:, 2] < 12.0)
        cargo_pts = off[cond_x & cond_y & cond_z]
        print(f"     {v['id']} 上方候选: {len(cargo_pts):,} pts (z>{body_z+0.3:.2f})", flush=True)
        if len(cargo_pts) < 800:
            print(f"      {v['id']} 无货物(空载?)", flush=True)
            continue
        clabels = DBSCAN(eps=0.5, min_samples=100, n_jobs=-1).fit_predict(cargo_pts)
        for lb in range(clabels.max() + 1):
            m = clabels == lb
            c = cargo_pts[m]
            if len(c) < 400:
                continue
            b = min_bbox_2d(c[:, :2])
            Lc, Wc = max(b[3], b[4]), min(b[3], b[4])
            Hc = c[:, 2].max() - c[:, 2].min()
            if Hc < 0.4 or Hc > 8.0:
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
            print(f"      货物 {all_cargoes[-1]['id']}: pts={len(c):,} "
                  f"L={Lc*100:.0f} W={Wc*100:.0f} H={Hc*100:.0f}cm "
                  f"z_bottom={c[:,2].min():.2f}", flush=True)

    print("[5] 输出 ...", flush=True)
    report = {
        "scene": "载货车",
        "device": "SHARE SLAM S20 / MID-360",
        "source": os.path.basename(LAS_IN),
        "total_points": len(ds),
        "ground_points": len(inliers),
        "off_ground_points": len(off),
        "vehicles": [{
            "id": v["id"], "point_count": len(v["pts"]),
            "length_m": round(v["L"], 2), "width_m": round(v["W"], 2),
            "body_z": round(v["body_z"], 2), "z_max": round(v["z_max"], 2),
            "center": [round(v["center"][0], 2), round(v["center"][1], 2)],
        } for v in vehicles],
        "cargoes": all_cargoes,
        "method": "v3-车体锚定+车体z主峰: 地面剔除→0-5m长条找车→车体主峰上方聚类",
        "notes": [
            "车体z主峰=该车bbox内z直方图低层峰值(1-5m带)",
            "货物=车体主峰上方0.3m~12m的聚类",
            "货物尺寸=OBB旋转卡壳, 高度=z跨度(底面即货底/车斗底)",
            "空载车(V3等)上方无货物点, 自动跳过",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    jpath = os.path.join(OUT_DIR, "载货车_result_v3.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"     JSON -> {jpath}", flush=True)
    print(f"\n完成! {len(all_cargoes)} 个货物, 耗时 {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
