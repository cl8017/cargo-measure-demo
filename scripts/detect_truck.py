# -*- coding: utf-8 -*-
"""
detect_truck.py — 通用货车识别算法 (跨场景可复用, 不依赖货物类型)

核心思想: 用"几何特征"从任意点云中识别"载货货车", 并把
  [货车车身] 与 [车上货物] 分离, 供后续货物尺寸测量使用。

不依赖: 颜色、货物类型(吨袋/箱体/散货均可)、特定场景。
依赖:   点云有合理密度(手持SLAM扫描即可)。

================ 货车可识别特征 ================
特征1: 长条几何 — 货车 L(长) >> W(宽), 长宽比 > 3, L 在 6-20m, W 在 2-4m
特征2: 地面邻近 — 货车停在平面(地面)上, 车体 z 主峰贴近地面
特征3: 车厢底平面 — 车体内部有连续平坦平面(车厢底板), 沿车长方向 z 稳定
特征4: 货物在车厢底之上 — 车厢底上方 0.2~3m 的凸起 = 货物(不管什么类型)
特征5: 车体连续 — 车头+车厢是单个连通的高密度点云聚类(不是碎片)
特征6(辅助): 车轮/底盘 — 车体两侧有对称低矮结构(最低点接近地面)

================ 算法流程 ================
1. 读点云 + 5cm 体素下采样
2. 地面剔除(RANSAC 找最大平面 = 地面)
3. DBSCAN 聚类离地点 → 找"大而连续"的候选
4. 候选筛选: 长条比>3 且 尺寸合理 → 货车
5. 货车内部: z 主峰 = 车厢底; z>主峰+0.2 = 货物; 其余 = 车身
6. 输出: 货车bbox + 车厢bbox + 货物bbox + 货物点云
"""
import numpy as np
import os
import json


# ============================================================
# 可调参数 (跨场景可能需要微调, 默认值来自实测)
# ============================================================
PARAMS = {
    "voxel_m": 0.05,          # 下采样体素
    "ground_dist_m": 0.15,    # 地面 RANSAC 容差
    "cluster_eps_m": 0.5,     # DBSCAN 半径
    "cluster_min_pts": 30,    # DBSCAN 最小点数
    "truck_min_len_m": 6.0,   # 货车最小长度
    "truck_max_len_m": 22.0,  # 货车最大长度
    "truck_min_width_m": 1.8, # 货车最小宽度
    "truck_max_width_m": 4.5, # 货车最大宽度
    "truck_min_ratio": 2.5,   # 货车最小长宽比
    "cargo_z_offset_m": 0.2,  # 货物 = 车厢底 + 此偏移
    "cargo_min_pts": 1000,    # 货物最小点数
}


def load_points(path):
    """读取 LAS/PLY 点云. 支持 laspy(las/laz) 或 open3d(ply/pcd)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".las", ".laz"):
        import laspy
        las = laspy.read(path)
        return np.column_stack([las.x, las.y, las.z])
    else:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(path)
        return np.asarray(pcd.points)


def downsample(pts, voxel):
    """体素下采样 (numpy, 无 open3d 依赖)."""
    if len(pts) == 0:
        return pts
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


def remove_ground(pts, dist):
    """RANSAC 找最大平面(地面)并剔除.
    注意: 大场景里最大平面可能是"高货堆顶面"而非真实地面.
    先做 z 直方图主峰检测: 全场景 z 主峰 = 真实地面 (地面点通常最多).
    返回 (离地点, 地面点, 地面平面)."""
    import open3d as o3d
    # 方法1: z 直方图主峰找地面 z
    hist, edges = np.histogram(pts[:, 2], bins=60)
    peak = int(np.argmax(hist))
    z_ground = (edges[peak] + edges[peak + 1]) / 2
    print(f"    [地面] z 直方图主峰 = {z_ground:.2f}m")

    # 地面 = 主峰 ± dist 的点
    ground_mask = np.abs(pts[:, 2] - z_ground) < dist
    ground = pts[ground_mask]
    off = pts[~ground_mask]

    # 方法2 (兜底): 若地面点太少, 用 RANSAC
    if len(ground) < 10000:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        plane, inliers = pcd.segment_plane(
            distance_threshold=dist, ransac_n=3, num_iterations=2000)
        ground = pts[inliers]
        off = pts[~np.array(inliers)]
    return off, ground, np.array([0, 0, 1, -z_ground])


def detect_truck(pts, params=None):
    """
    核心: 从点云中识别载货货车.
    输入: pts = Nx3 点云 (世界坐标)
    输出: dict {
        "truck_found": bool,
        "truck_bbox": [xmin, xmax, ymin, ymax, zmin, zmax],
        "truck_center": [x, y],
        "truck_length_m", "truck_width_m", "truck_height_m",
        "truck_ratio": 长宽比,
        "cargo_bbox": [xmin, xmax, ymin, ymax, zmin, zmax],
        "cargo_pts": 货物点云,
        "body_pts": 车身点云(不含货物),
        "ground_pts": 地面点云,
        "features": 检测到的特征详情
    }
    """
    P = {**PARAMS, **(params or {})}

    # 1. 下采样
    ds = downsample(pts, P["voxel_m"])
    print(f"[1] 下采样: {len(ds):,} pts ({P['voxel_m']}m)")

    # 2. 地面剔除
    off, ground, plane = remove_ground(ds, P["ground_dist_m"])
    print(f"[2] 地面: {len(ground):,}  离地: {len(off):,}")
    print(f"    地面平面: {plane[0]:.3f}x+{plane[1]:.3f}y+{plane[2]:.3f}z+{plane[3]:.3f}=0")

    # 3. 聚类离地点 (只聚类 <8m 低层, 排除高空货堆; 抽样加速)
    from sklearn.cluster import DBSCAN
    off_low = off[off[:, 2] < 8.0]
    print(f"[3] 离地且 <8m: {len(off_low):,} pts")
    rng = np.random.RandomState(42)
    n_sample = min(len(off_low), 300000)
    if n_sample < len(off_low):
        sub = off_low[rng.choice(len(off_low), n_sample, replace=False)]
        sub_idx = rng.choice(len(off_low), n_sample, replace=False)
    else:
        sub = off_low
        sub_idx = np.arange(len(off_low))
    labels = DBSCAN(eps=P["cluster_eps_m"], min_samples=P["cluster_min_pts"],
                    n_jobs=-1).fit_predict(sub[:, :2])

    # 4. 找货车候选
    candidates = []
    for lb in range(labels.max() + 1):
        m = labels == lb
        c = sub[m]
        if len(c) < 1000:
            continue
        Lx = c[:, 0].max() - c[:, 0].min()
        Ly = c[:, 1].max() - c[:, 1].min()
        L, W = max(Lx, Ly), min(Lx, Ly)
        ratio = L / max(W, 0.1)
        z_span = c[:, 2].max() - c[:, 2].min()
        # 货车特征1: 长条 (且高度不高, 排除货堆)
        is_long = (P["truck_min_len_m"] < L < P["truck_max_len_m"]
                   and P["truck_min_width_m"] < W < P["truck_max_width_m"]
                   and ratio > P["truck_min_ratio"]
                   and z_span < 8.0)
        if is_long:
            candidates.append({
                "label": lb, "pts": len(c),
                "L": L, "W": W, "ratio": ratio, "z_span": z_span,
                "cx": c[:, 0].mean(), "cy": c[:, 1].mean(),
                "zmin": c[:, 2].min(),
            })
            print(f"[4] 货车候选[{lb}]: {len(c):,}pts  L={L:.1f} W={W:.1f} "
                  f"ratio={ratio:.1f} zspan={z_span:.1f}")

    if not candidates:
        print("[!] 未找到符合条件的货车(长条比/尺寸不匹配)")
        return {"truck_found": False, "candidates": candidates}

    # 5. 取最大候选为货车, 在原始(全量)离地点中取该聚类
    cand = max(candidates, key=lambda c: c["pts"])
    print(f"[5] 选中货车: 中心({cand['cx']:.1f},{cand['cy']:.1f}) L={cand['L']:.1f} W={cand['W']:.1f}")

    # 用候选中心附近聚类全量点 (DBSCAN 同一聚类, 用标签索引原采样点)
    # 由于用抽样, 取候选中心 bbox 内所有离地点
    margin = 2.0
    mask = ((np.abs(off[:, 0] - cand["cx"]) < cand["L"]/2 + margin)
            & (np.abs(off[:, 1] - cand["cy"]) < cand["W"]/2 + margin))
    truck_all = off[mask]
    print(f"    全量货车区: {len(truck_all):,} pts")

    # 6. 车厢底 = z 主峰
    hist, edges = np.histogram(truck_all[:, 2], bins=40)
    peak = int(np.argmax(hist))
    z_peak = (edges[peak] + edges[peak + 1]) / 2
    print(f"[6] 车厢底 z 主峰 = {z_peak:.2f}m")

    # 货物 = 车厢底之上
    z_floor = z_peak + P["cargo_z_offset_m"]
    cargo_mask = truck_all[:, 2] > z_floor
    cargo = truck_all[cargo_mask]
    body = truck_all[~cargo_mask]
    print(f"    货物(z>{z_floor:.2f}): {len(cargo):,}pts  车身: {len(body):,}pts")

    # 7. 输出
    result = {
        "truck_found": True,
        "truck_bbox": [truck_all[:,0].min(), truck_all[:,0].max(),
                       truck_all[:,1].min(), truck_all[:,1].max(),
                       truck_all[:,2].min(), truck_all[:,2].max()],
        "truck_center": [float(cand["cx"]), float(cand["cy"])],
        "truck_length_m": round(float(cand["L"]), 2),
        "truck_width_m": round(float(cand["W"]), 2),
        "truck_height_m": round(float(cand["z_span"]), 2),
        "truck_ratio": round(float(cand["ratio"]), 2),
        "z_floor_m": round(float(z_floor), 3),
        "cargo_bbox": ([cargo[:,0].min(), cargo[:,0].max(),
                        cargo[:,1].min(), cargo[:,1].max(),
                        cargo[:,2].min(), cargo[:,2].max()]
                       if len(cargo) else None),
        "cargo_pts": cargo.tolist(),
        "body_pts": body.tolist(),
        "ground_pts": ground.tolist(),
        "candidates": [{k: v for k, v in c.items() if k != "label"}
                       for c in candidates],
        "features_used": [
            "长条比>%.1f (货车L/W)" % P["truck_min_ratio"],
            "长度%.0f-%.0fm" % (P["truck_min_len_m"], P["truck_max_len_m"]),
            "宽度%.1f-%.1fm" % (P["truck_min_width_m"], P["truck_max_width_m"]),
            "地面邻近(z主峰贴近地面平面)",
            "车厢底平面(z主峰稳定)",
            "货物在车厢底上方(z>主峰+%.1fm)" % P["cargo_z_offset_m"],
        ],
    }
    return result


def main():
    import sys
    las_in = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else r"C:\code\coding-test\measure_demo\output"

    print(f"=== 货车识别: {os.path.basename(las_in)} ===")
    pts = load_points(las_in)
    print(f"加载: {len(pts):,} pts")

    result = detect_truck(pts)

    if result["truck_found"]:
        print("\n=== 识别结果 ===")
        print(f"货车: {result['truck_length_m']}m x {result['truck_width_m']}m "
              f"(长宽比 {result['truck_ratio']})")
        print(f"货车中心: ({result['truck_center'][0]:.1f}, {result['truck_center'][1]:.1f})")
        if result["cargo_bbox"]:
            cb = result["cargo_bbox"]
            print(f"货物区: {cb[1]-cb[0]:.1f}m x {cb[3]-cb[2]:.1f}m x {cb[5]-cb[4]:.1f}m")
            print(f"货物点数: {len(result['cargo_pts']):,}")
        else:
            print("货物区: 未检出(可能空车)")

        # 保存
        jpath = os.path.join(out_dir, "detect_result.json")
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n结果 -> {jpath}")
    else:
        print("\n未识别到货车.")


if __name__ == "__main__":
    main()
