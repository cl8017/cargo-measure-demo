# -*- coding: utf-8 -*-
"""
extract_viewer.py — 从 LAS 提取载货车(V1)区域点云, 按 地面/车体/货物 分类,
输出为 JSON(局部坐标), 供 HTML 3D 查看器使用。

统一坐标系: 以载货车中心为原点, x/y 为世界坐标减车中心, z 为相对地面(z_ground=0)。
地面 z 取 RANSAC 地面平面的平均 z 作为 z=0 参考。

分类逻辑与 cargo_delivery.py 一致:
  - 地面: RANSAC 平面 inliers (周围 ±20m, 抽稀)
  - 车体: V1 载货车 bbox 内, z < 车斗底+0.5
  - 货物: V1 车斗上方聚类 (V1C2/V1C3/V1C4)
"""
import json
import os
import numpy as np

BASE = r"C:\code\coding-test"
LAS_IN = os.path.join(BASE, r"Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las")
OUT_DIR = os.path.join(BASE, "measure_demo", "output")

# V1 载货车 (cargo_delivery 结果)
V_CX, V_CY = 2.48, -21.42
V_L, V_W = 16.12, 2.83
BODY_Z_PEAK = 1.53     # 车体主峰(相对地面)

# 货物中心 (cargo_delivery 结果, 相对世界坐标)
CARGOES = [
    {"id": "V1C2", "L": 137, "W": 117, "H": 160, "cx": 2.37, "cy": -21.59},
    {"id": "V1C3", "L": 102, "W": 97, "H": 80, "cx": 3.29, "cy": -24.85},
    {"id": "V1C4", "L": 100, "W": 87, "H": 183, "cx": 3.89, "cy": -21.72},
]


def load_points(path):
    import laspy
    las = laspy.read(path)
    return np.column_stack([las.x, las.y, las.z])


def main():
    pts = load_points(LAS_IN)
    print(f"原始: {len(pts):,} pts")

    # 下采样 5cm (与测量一致)
    comb = (np.floor(pts / 0.05).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    ds = pts[idx]
    print(f"下采样: {len(ds):,} pts")

    # 地面: 直接取 z<0.5 的真实地面点(载货车周围 ±20m), 不用 RANSAC 大平面
    g_in = (np.abs(ds[:, 0] - V_CX) < 20) & (np.abs(ds[:, 1] - V_CY) < 20) & (ds[:, 2] < 0.5)
    ground = ds[g_in]
    if len(ground) > 30000:
        rng = np.random.RandomState(1)
        ground = ground[rng.choice(len(ground), 30000, replace=False)]
    z_ref = 0.0
    print(f"地面(z<0.5, 周围20m): {len(ground):,} pts")

    # 统一到局部坐标: x-=V_CX, y-=V_CY, z-=z_ref
    def local(pts3):
        out = pts3.copy()
        out[:, 0] -= V_CX
        out[:, 1] -= V_CY
        out[:, 2] -= z_ref
        return out

    ground = local(ground)
    print(f"地面局部: {len(ground):,} pts")

    # V1 载货车 bbox 范围 (含货物)
    hW, hL = V_W / 2 + 1.0, V_L / 2 + 1.5
    in_veh = (np.abs(ds[:, 0] - V_CX) < hW) & (np.abs(ds[:, 1] - V_CY) < hL)
    veh_pts = local(ds[in_veh])
    print(f"载货车区域: {len(veh_pts):,} pts")

    # 分类 (货物真实 z: -0.87~2.14, 车体 z<0.9; 以货物中心区分)
    body = veh_pts[(veh_pts[:, 2] < 0.5)]  # 车体低层
    cargo_zone = veh_pts[(veh_pts[:, 2] >= 0.5) & (veh_pts[:, 2] < 3.0)]
    print(f"车体: {len(body):,} pts, 货物候选: {len(cargo_zone):,} pts")

    # 货物聚类并匹配 ID
    cargo_out = []
    if len(cargo_zone) > 100:
        from sklearn.cluster import DBSCAN
        clabels = DBSCAN(eps=0.4, min_samples=50, n_jobs=-1).fit_predict(cargo_zone)
        for lb in range(clabels.max() + 1):
            m = clabels == lb
            c = cargo_zone[m]
            if len(c) < 150:
                continue
            # 匹配 CARGOES (聚类中心 vs 货物中心, 局部坐标)
            ccx, ccy = c[:, 0].mean(), c[:, 1].mean()
            matched = None
            for cg in CARGOES:
                d = np.hypot(ccx - (cg["cx"] - V_CX), ccy - (cg["cy"] - V_CY))
                if d < 2.5:
                    matched = cg["id"]
                    break
            for pt in c:
                cargo_out.append([pt[0], pt[1], pt[2], 0.0 if matched is None else 1.0])
    print(f"货物: {len(cargo_out):,} pts")

    result = {
        "meta": {
            "scene": "载货车",
            "vehicle": {"id": "V1", "L_m": V_L, "W_m": V_W, "center": [V_CX, V_CY], "z_ref": z_ref},
            "cargoes": [{"id": c["id"], "L_cm": c["L"], "W_cm": c["W"], "H_cm": c["H"]}
                        for c in CARGOES],
        },
        "ground": ground.tolist(),
        "body": body.tolist(),
        "cargo": cargo_out,
    }
    jpath = os.path.join(OUT_DIR, "viewer_data.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"\n输出 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
    print(f"  地面 {len(ground):,} + 车体 {len(body):,} + 货物 {len(cargo_out):,}")
    # 打印范围供调试
    allp = np.vstack([ground, body, np.array(cargo_out)[:, :3]]) if cargo_out else np.vstack([ground, body])
    print(f"  局部坐标范围 x:[{allp[:,0].min():.1f},{allp[:,0].max():.1f}] "
          f"y:[{allp[:,1].min():.1f},{allp[:,1].max():.1f}] z:[{allp[:,2].min():.1f},{allp[:,2].max():.1f}]")


if __name__ == "__main__":
    main()
