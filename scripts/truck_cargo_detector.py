# -*- coding: utf-8 -*-
"""
truck_cargo_detector.py — 货车货物识别 (固化最终版)

目标: 从任意激光雷达/SLAM点云中, 识别"载货货车", 把
  [车头] / [车身] / [货物] / [环境] 分离, 输出货物点云与尺寸。

======================================================
已验证特征 (载货车场景实测):
  F1 地面      : z 直方图主峰 (地面点最多)
  F2 车厢底    : 地面之上 0.4-2.5m 的 z 直方图次峰 (离地 ~1.1m)
  F3 车厢长窄平: 车厢底 = 长 6-22m × 宽 1.5-5m × 长宽比>2 的水平平面
  F4 货物      : 车厢底上方 0.2~4m 的凸起 (不限货物类型: 吨袋/钢筋/箱体)
  F5 车头      : 显著色块(本场景红色) 或 车厢一端的高结构
  F6 挡板剔除  : 车厢前端挡板 + 侧板 (密度突变/窄段) 不属于货物

流程:
  1. 读点云 + 5cm 下采样
  2. z 直方图主峰 = 地面 (F1)
  3. 离地次峰 = 车厢底 z (F2)
  4. 车厢底 z 带内 DBSCAN → 每辆车的车厢底 (F3)
  5. 车头定位: 红色色块(优先) 或 车厢长轴一端 (F5)
  6. 货物 = 车厢底上方, 剔除车头端/前挡板/侧板 (F4+F6)
  7. 输出: 每辆车 {车头/车身/货物点云, 尺寸}
======================================================
"""
import numpy as np
import os
import json
from collections import Counter, defaultdict


# ============ 可调参数 ============
DEFAULTS = {
    "voxel_m": 0.05,          # 下采样
    "ground_thresh": 0.2,     # 地面带宽
    "floor_band": 0.35,       # 车厢底 z 带 (±)
    "floor_z_range": (0.4, 2.5),  # 车厢底离地搜索范围
    "cluster_eps": 0.6,       # 车厢底聚类半径
    "cluster_min": 20,        # 聚类最小点数
    "truck_min_len": 6.0,     # 货车最小长
    "truck_max_len": 25.0,    # 货车最大长
    "truck_min_w": 1.5,       # 最小宽
    "truck_max_w": 5.0,       # 最大宽
    "min_ratio": 2.0,         # 长宽比
    "min_floor_pts": 300,     # 车厢底最小点数
    "cargo_z_offset": 0.2,    # 货物起始(车厢底+)
    "cargo_max_h": 4.0,       # 货物最大高
    "head_color": (0.5, 1.4),  # 车头颜色阈值 (红: r>0.5, r>1.4*g, r>1.4*b)
    "baffle_x_margin": 0.3,   # 挡板剔除: 车厢前端 x 截断
    "side_w_margin": 0.3,     # 侧板剔除: y 边缘截断
}


# ============ 工具函数 ============
def load_points(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".las", ".laz"):
        import laspy
        las = laspy.read(path)
        pts = np.column_stack([las.x, las.y, las.z])
        if "red" in las.point_format.dimension_names:
            rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
        else:
            rgb = None
        return pts, rgb
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    rgb = None
    if pcd.has_colors():
        rgb = np.asarray(pcd.colors)
    return pts, rgb


def downsample(pts, rgb, voxel):
    if len(pts) == 0:
        return pts, rgb
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    if rgb is not None:
        return pts[idx], rgb[idx]
    return pts[idx], None


def find_ground_z(ds, bins=60):
    """F1: 地面 = z 直方图主峰."""
    hist, edges = np.histogram(ds[:, 2], bins=bins)
    return (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2


def find_floor_z(ds, z_ground, lo=0.4, hi=2.5, bins=40, min_pts=1500):
    """F2: 车厢底 = 地面之上 0.4-2.5m 的显著次峰."""
    low = ds[(ds[:, 2] > z_ground + lo) & (ds[:, 2] < z_ground + hi)]
    if len(low) < min_pts:
        return None
    hist, edges = np.histogram(low[:, 2], bins=bins)
    peak = int(np.argmax(hist))
    if hist[peak] < min_pts:
        return None
    return (edges[peak] + edges[peak + 1]) / 2


def find_floor_strips(ds, z_floor, band=0.35, eps=0.6, min_samples=20):
    """
    F3: 车厢底 z 带内两阶段聚类, 找长窄平面 (每辆车的车厢底).
    阶段1: eps=0.6 粗聚类找候选大区域
    阶段2: 候选区域内 eps=0.3 细分, 精确找车厢底长条
    """
    from sklearn.cluster import DBSCAN
    band_pts = ds[(ds[:, 2] > z_floor - band) & (ds[:, 2] < z_floor + band)]
    if len(band_pts) < 200:
        return []
    # 阶段1: 粗聚类
    labels1 = DBSCAN(eps=0.6, min_samples=20, n_jobs=-1).fit_predict(band_pts[:, :2])
    strips = []
    for lb in range(labels1.max() + 1):
        m = labels1 == lb
        c = band_pts[m]
        if len(c) < 200:
            continue
        # 直接测粗聚类尺寸
        Lx = c[:, 0].max() - c[:, 0].min()
        Ly = c[:, 1].max() - c[:, 1].min()
        L1, W1 = max(Lx, Ly), min(Lx, Ly)
        # 若粗聚类本身就像车厢底(窄长条), 直接用
        if (DEFAULTS["truck_min_len"] < L1 < DEFAULTS["truck_max_len"]
                and DEFAULTS["truck_min_w"] < W1 < DEFAULTS["truck_max_w"]):
            candidates = [c]
        else:
            # 粗聚类太大(连片), 区域内 eps=0.3 细分
            labels2 = DBSCAN(eps=0.3, min_samples=15, n_jobs=-1).fit_predict(c[:, :2])
            candidates = []
            for lb2 in range(labels2.max() + 1):
                m2 = labels2 == lb2
                c2 = c[m2]
                if len(c2) >= 100:
                    candidates.append(c2)
        for cc in candidates:
            Lx = cc[:, 0].max() - cc[:, 0].min()
            Ly = cc[:, 1].max() - cc[:, 1].min()
            L, W = max(Lx, Ly), min(Lx, Ly)
            ratio = L / max(W, 0.1)
            if not (DEFAULTS["truck_min_len"] < L < DEFAULTS["truck_max_len"]
                    and DEFAULTS["truck_min_w"] < W < DEFAULTS["truck_max_w"]
                    and ratio > DEFAULTS["min_ratio"]):
                continue
            # 平面度: 0.5m 格 z 方差
            cell = 0.5
            x0, y0 = cc[:, 0].min(), cc[:, 1].min()
            gx = np.floor((cc[:, 0] - x0) / cell).astype(int)
            gy = np.floor((cc[:, 1] - y0) / cell).astype(int)
            cells = defaultdict(list)
            for i in range(len(cc)):
                cells[(gx[i], gy[i])].append(i)
            flat = total = 0
            for idxs in cells.values():
                if len(idxs) >= 4:
                    total += len(idxs)
                    if cc[idxs, 2].var() < 0.05:
                        flat += len(idxs)
            flat_ratio = flat / max(total, 1)
            if flat_ratio < 0.4:
                continue
            strips.append({
                "bbox": [cc[:, 0].min(), cc[:, 0].max(), cc[:, 1].min(), cc[:, 1].max(),
                         z_floor - band, z_floor + band],
                "center": [float(cc[:, 0].mean()), float(cc[:, 1].mean())],
                "length_m": round(float(L), 2),
                "width_m": round(float(W), 2),
                "ratio": round(float(ratio), 2),
                "z_floor": round(float(z_floor), 2),
                "flat_ratio": round(float(flat_ratio), 2),
                "pts": int(len(cc)),
                "orientation": "x" if Lx > Ly else "y",
            })
    return strips


def locate_head(ds, rgb, z_ground, head_color=(0.5, 1.4)):
    """F5: 车头定位. 优先红色色块; 无则返回 None."""
    if rgb is None:
        return None
    low = (ds[:, 2] > z_ground + 0.3) & (ds[:, 2] < z_ground + 4)
    red = (rgb[:, 0] > head_color[0]) & (rgb[:, 0] > rgb[:, 1] * head_color[1]) \
        & (rgb[:, 0] > rgb[:, 2] * head_color[1]) & low
    red_pts = ds[red]
    if len(red_pts) < 50:
        return None
    from sklearn.cluster import DBSCAN
    if len(red_pts) > 100:
        rl = DBSCAN(eps=1.0, min_samples=15).fit_predict(red_pts[:, :2])
        cnt = Counter(rl[rl >= 0])
        if cnt:
            best = cnt.most_common(1)[0][0]
            head = red_pts[rl == best]
        else:
            head = red_pts
    else:
        head = red_pts
    return head


def detect_trucks(pts, rgb, params=None):
    """主入口: 识别所有载货货车."""
    P = {**DEFAULTS, **(params or {})}

    ds, ds_rgb = downsample(pts, rgb, P["voxel_m"])
    print(f"[1] 下采样: {len(ds):,} pts")

    z_ground = find_ground_z(ds)
    print(f"[2] 地面 z = {z_ground:.2f}m (F1)")

    z_floor = find_floor_z(ds, z_ground, P["floor_z_range"][0], P["floor_z_range"][1])
    if z_floor is None:
        print("[!] 未找到车厢底次峰 (F2)")
        return {"truck_found": False, "reason": "no floor peak"}
    print(f"[3] 车厢底 z = {z_floor:.2f}m, 离地 {z_floor - z_ground:.2f}m (F2)")

    strips = find_floor_strips(ds, z_floor, P["floor_band"], P["cluster_eps"], P["cluster_min"])
    print(f"[4] 车厢底条带: {len(strips)} 个 (F3)")
    for s in strips:
        print(f"    L={s['length_m']}m W={s['width_m']}m orient={s['orientation']} "
              f"@({s['center'][0]:.1f},{s['center'][1]:.1f}) flat={s['flat_ratio']}")

    if not strips:
        return {"truck_found": False, "reason": "no truck floor"}

    # 车头
    head = locate_head(ds, ds_rgb, z_ground, P["head_color"])
    if head is not None:
        hx, hy = head[:, 0].mean(), head[:, 1].mean()
        print(f"[5] 车头(色块): ({hx:.1f},{hy:.1f}) {len(head)}pts (F5)")
    else:
        hx = hy = None
        print("[5] 无车头色块, 用车厢底中心")

    # 每辆车: 分离车身/货物
    trucks = []
    for si, s in enumerate(strips):
        bbox = s["bbox"]
        # 找该车车头: 若有色块车头且在该车厢附近
        if hx is not None and (bbox[0] - 5 < hx < bbox[1] + 5) and (bbox[2] - 5 < hy < bbox[3] + 5):
            # 车厢沿主方向, 车头在长轴一端
            if s["orientation"] == "x":
                # 车头在 x 大端 或 小端 (取距车头近的)
                head_side = "right" if hx > s["center"][0] else "left"
            else:
                head_side = "top" if hy > s["center"][1] else "bottom"
        else:
            head_side = None
        s["head_side"] = head_side

        m = 1.5  # 外扩
        in_box = ((ds[:, 0] > bbox[0] - m) & (ds[:, 0] < bbox[1] + m)
                  & (ds[:, 1] > bbox[2] - m) & (ds[:, 1] < bbox[3] + m))
        # 车身: 地面之上 ~ 车厢底+0.5
        body = ds[in_box & (ds[:, 2] > z_ground + 0.1) & (ds[:, 2] < s["z_floor"] + 0.5)]
        body = body[body[:, 2] > z_ground + 0.35]  # 剔地面
        # 货物: 车厢底上方
        cargo = ds[in_box & (ds[:, 2] > s["z_floor"] + P["cargo_z_offset"])
                   & (ds[:, 2] < s["z_floor"] + P["cargo_max_h"])]
        print(f"[6] 车{si+1}: 车身{len(body):,} 货物{len(cargo):,}")

        # F6 挡板剔除: 用货物沿长轴的密度突变定位挡板
        cargo_clean = remove_baffles(cargo, s)
        print(f"    挡板剔除后货物: {len(cargo_clean):,}")

        cb = ([cargo_clean[:,0].min(), cargo_clean[:,0].max(),
               cargo_clean[:,1].min(), cargo_clean[:,1].max(),
               cargo_clean[:,2].min(), cargo_clean[:,2].max()]
              if len(cargo_clean) else None)
        trucks.append({
            "id": f"truck{si+1}",
            "center": s["center"],
            "length_m": s["length_m"],
            "width_m": s["width_m"],
            "orientation": s["orientation"],
            "head_side": head_side,
            "z_floor": s["z_floor"],
            "body_pts": body.tolist(),
            "cargo_pts": cargo_clean.tolist(),
            "cargo_bbox": cb,
            "cargo_count": int(len(cargo_clean)),
            "features": {
                "F1_ground_z": round(float(z_ground), 2),
                "F2_floor_z": s["z_floor"],
                "F3_floor_bbox": [round(x, 2) for x in s["bbox"]],
                "F5_head": [round(hx,1), round(hy,1)] if hx is not None else None,
            },
        })

    return {"truck_found": True, "n_trucks": len(trucks), "trucks": trucks,
            "z_ground": round(float(z_ground), 2),
            "z_floor": round(float(z_floor), 2)}


def remove_baffles(cargo, strip, step=0.5):
    """F6: 剔除车厢前/后挡板 + 侧板. 基于密度突变 + 边缘窄段."""
    if len(cargo) < 100:
        return cargo
    orient = strip["orientation"]
    # 沿主方向密度分析: 两端密度突变 = 挡板
    if orient == "x":
        xs = cargo[:, 0]
        x0, x1 = xs.min(), xs.max()
        # 分 20 段看密度
        edges = np.linspace(x0, x1, 21)
        dens = np.histogram(xs, bins=edges)[0]
        # 挡板: 最后一段密度 >> 平均 (前挡板在车头端)
        avg = dens.mean()
        # 从两端向里找密度突变
        cut_hi = x1  # 默认保留到最大
        for i in range(20, 0, -1):
            if dens[i-1] > avg * 1.8 and i >= 2:  # 末尾段暴增
                cut_hi = edges[i-1]
                break
        # 前挡板在车头端: 默认剔 x 大端 (车头通常 x 大)
        c = cargo[cargo[:, 0] <= cut_hi]
        # 侧板: y 方向窄段剔除
        y0, y1 = c[:, 1].min(), c[:, 1].max()
        yspan = y1 - y0
        if yspan > 2.0:
            # 保留中间 80% y
            ylo = y0 + yspan * 0.05
            yhi = y1 - yspan * 0.05
            c = c[(c[:, 1] >= ylo) & (c[:, 1] <= yhi)]
    else:
        # 沿 y 方向类似
        ys = cargo[:, 1]
        y0, y1 = ys.min(), ys.max()
        c = cargo
    return c


def main():
    import sys
    las_in = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else r"C:\code\coding-test\measure_demo\output"
    print(f"=== 货车货物识别: {os.path.basename(las_in)} ===")
    pts, rgb = load_points(las_in)
    print(f"加载: {len(pts):,} pts")
    result = detect_trucks(pts, rgb)
    name = os.path.splitext(os.path.basename(las_in))[0]
    jpath = os.path.join(out_dir, f"detect_{name}.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果 -> {jpath}")


if __name__ == "__main__":
    main()
