# -*- coding: utf-8 -*-
"""
detect_truck_final.py — 货车识别 (通用最终版, 基于实测验证)

==================== 货车可识别特征 (全部不依赖颜色/货物类型) ====================
特征F1 [地面主峰]     : 全场景 z 直方图最大峰 = 地面 (地面点数量最多)
特征F2 [车厢底次峰]   : 地面之上 0.4-2.5m 的 z 直方图次峰 = 车厢底板高度
特征F3 [车厢底平面]   : 车厢底是一个"长窄平的连续平面": 长6-22m, 宽1.5-5m,
                        长宽比>2, 局部 z 方差小(平坦)
特征F4 [货物在车厢底上]: 车厢底上方 0.3~4m 的凸起 = 货物 (不论吨袋/箱体/散货)
特征F5 [地面邻近]     : 车厢底离地 0.9-1.3m (货车底盘高度)

==================== 算法流程 ====================
1. 读点云 + 5cm 下采样
2. z 直方图主峰 = 地面 (F1)
3. 离地 z 直方图次峰 = 车厢底 z (F2)
4. 车厢底 z ± 带内 DBSCAN 聚类 → 每个聚类 = 一辆车的车厢底 (F3)
   过滤: 长6-22m, 宽1.5-5m, 长宽比>2
5. 每辆车: 车厢底上方点 = 货物 (F4); 车厢底+下方 = 车身 (F5)
6. 输出: 所有识别到的货车, 每个含 车身点云 + 货物点云 + 尺寸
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


def downsample(pts, voxel=0.05):
    if len(pts) == 0:
        return pts
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


def find_ground_z(ds, bins=60):
    """F1: 地面 = z 直方图主峰."""
    hist, edges = np.histogram(ds[:, 2], bins=bins)
    return (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2


def find_floor_z(ds, z_ground, bins=40, min_pts=1500):
    """F2: 车厢底 = 地面之上 0.4-2.5m 的显著次峰."""
    low = ds[(ds[:, 2] > z_ground + 0.4) & (ds[:, 2] < z_ground + 2.5)]
    if len(low) < min_pts:
        return None
    hist, edges = np.histogram(low[:, 2], bins=bins)
    peak = int(np.argmax(hist))
    if hist[peak] < min_pts:
        return None
    return (edges[peak] + edges[peak + 1]) / 2


def find_truck_floors(ds, z_floor, band=0.25, eps=0.6, min_samples=20):
    """
    F3: 车厢底 z 带内 DBSCAN 聚类 → 每辆车的车厢底平面.
    过滤长条形态. 返回车厢底列表.
    """
    from sklearn.cluster import DBSCAN
    band_pts = ds[(ds[:, 2] > z_floor - band) & (ds[:, 2] < z_floor + band)]
    if len(band_pts) < 300:
        return []
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(band_pts[:, :2])
    floors = []
    for lb in range(labels.max() + 1):
        m = labels == lb
        c = band_pts[m]
        if len(c) < 300:
            continue
        Lx = c[:, 0].max() - c[:, 0].min()
        Ly = c[:, 1].max() - c[:, 1].min()
        L, W = max(Lx, Ly), min(Lx, Ly)
        ratio = L / max(W, 0.1)
        # 长窄平面 = 车厢底
        if 6.0 < L < 25.0 and 1.5 < W < 5.0 and ratio > 2.0:
            # 平面度: 局部 z 方差
            cell = 0.5
            from collections import defaultdict
            x0, y0 = c[:, 0].min(), c[:, 1].min()
            gx = np.floor((c[:, 0] - x0) / cell).astype(int)
            gy = np.floor((c[:, 1] - y0) / cell).astype(int)
            cells = defaultdict(list)
            for i in range(len(c)):
                cells[(gx[i], gy[i])].append(i)
            flat = 0
            total = 0
            for idxs in cells.values():
                if len(idxs) >= 4:
                    total += len(idxs)
                    if c[idxs, 2].var() < 0.04:
                        flat += len(idxs)
            flat_ratio = flat / max(total, 1)
            if flat_ratio < 0.4:
                continue
            floors.append({
                "bbox": [c[:,0].min(), c[:,0].max(), c[:,1].min(), c[:,1].max(),
                         z_floor - band, z_floor + band],
                "center": [float(c[:, 0].mean()), float(c[:, 1].mean())],
                "length_m": round(float(L), 2),
                "width_m": round(float(W), 2),
                "ratio": round(float(ratio), 2),
                "z_floor": round(float(z_floor), 2),
                "flat_ratio": round(float(flat_ratio), 2),
                "pts": int(len(c)),
            })
    return floors


def detect_trucks(pts, params=None):
    """主入口: 识别场景中所有载货货车. 返回结果 dict."""
    P = {"voxel_m": 0.05, "floor_band": 0.25, "cargo_z_offset": 0.25,
         "cargo_max_h": 6.0, "margin": 1.5, "floor_min_pts": 1500}
    P.update(params or {})

    ds = downsample(pts, P["voxel_m"])
    print(f"[1] 下采样: {len(ds):,} pts")

    z_ground = find_ground_z(ds)
    print(f"[2] 地面 z = {z_ground:.2f}m (F1 地面主峰)")

    z_floor = find_floor_z(ds, z_ground, min_pts=P["floor_min_pts"])
    if z_floor is None:
        print("[!] 未找到车厢底次峰 (F2)")
        return {"truck_found": False, "reason": "no floor peak"}
    print(f"[3] 车厢底 z = {z_floor:.2f}m, 离地 {z_floor - z_ground:.2f}m (F2 车厢底次峰)")

    floors = find_truck_floors(ds, z_floor, band=P["floor_band"])
    print(f"[4] 识别到 {len(floors)} 个车厢底平面 (F3 长窄平):")
    for f in floors:
        print(f"    L={f['length_m']}m W={f['width_m']}m flat={f['flat_ratio']} "
              f"@({f['center'][0]:.1f},{f['center'][1]:.1f})")

    if not floors:
        return {"truck_found": False, "reason": "no truck floor"}

    # 每个车厢 → 车身 + 货物
    trucks = []
    for fi, f in enumerate(floors):
        bbox = f["bbox"]
        m = P["margin"]
        in_box = ((ds[:, 0] > bbox[0] - m) & (ds[:, 0] < bbox[1] + m)
                  & (ds[:, 1] > bbox[2] - m) & (ds[:, 1] < bbox[3] + m))
        # F5 车身: 地面之上 ~ 车厢底+0.5
        body = ds[in_box & (ds[:, 2] > z_ground + 0.1) & (ds[:, 2] < f["z_floor"] + 0.5)]
        # F4 货物: 车厢底上方
        cargo = ds[in_box & (ds[:, 2] > f["z_floor"] + P["cargo_z_offset"])
                   & (ds[:, 2] < f["z_floor"] + P["cargo_max_h"])]
        print(f"[5] 货车{fi+1}: 车身{len(body):,} 货物{len(cargo):,}")

        cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
               cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
        trucks.append({
            "id": f"truck{fi+1}",
            "center": f["center"],
            "length_m": f["length_m"],
            "width_m": f["width_m"],
            "z_floor": f["z_floor"],
            "body_pts": body.tolist(),
            "cargo_pts": cargo.tolist(),
            "cargo_bbox": cb,
            "cargo_count": int(len(cargo)),
            "features": {
                "F1_ground_z": round(float(z_ground), 2),
                "F2_floor_z": f["z_floor"],
                "F3_floor_bbox": [round(x,2) for x in f["bbox"]],
                "F3_flat_ratio": f["flat_ratio"],
            },
        })

    return {"truck_found": True, "n_trucks": len(trucks), "trucks": trucks,
            "z_ground": round(float(z_ground), 2),
            "z_floor": round(float(z_floor), 2)}


def main():
    import sys
    las_in = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else r"C:\code\coding-test\measure_demo\output"
    print(f"=== 货车识别: {os.path.basename(las_in)} ===")
    pts = load_points(las_in)
    print(f"加载: {len(pts):,} pts")
    result = detect_trucks(pts)
    jpath = os.path.join(out_dir, "detect_truck_final_result.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果 -> {jpath}")


if __name__ == "__main__":
    main()
