# -*- coding: utf-8 -*-
"""gangjin_analyze.py — 钢筋工字钢场景分析模块 (供 analyze_server 调用).
返回: {scene, n_pieces, pieces:[{name,L,W,H,color,pts[]}], truck_box, log}
流程(最终交付法 v2):
  1. 货车区裁剪 x[4.5,27] y[-2.5,7.5]
  2. 货物区 x[13.2,25.4] y[0.35,6.15] z[-1.6,-0.15] + 剔红(车厢底板)
  3. 下层 z[-1.04,-0.65] / 上层 z[-0.65,-0.26]
  4. 上层: 原始点 0.02m 下采样 → 3D DBSCAN(eps=0.08) → 3件
  5. 下层: 借上层对应件 OBB 切 (下1↔上2, 下2↔上3, 下3↔上1)
  6. 每件 OBB 测 长宽高
"""
import numpy as np
import os
from collections import Counter
from sklearn.cluster import DBSCAN


def load_points(path):
    import laspy
    las = laspy.read(path)
    pts = np.column_stack([las.x, las.y, las.z])
    if "red" in las.point_format.dimension_names:
        rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
    else:
        rgb = None
    return pts, rgb


def downsample(layer, step=0.02):
    comb = (np.floor(layer / step).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return layer[idx]


def thresh(arr, n, seed=7):
    if len(arr) > n:
        rng = np.random.RandomState(seed)
        sel = rng.choice(len(arr), n, replace=False)
        return arr[sel]
    return arr


def obb(p):
    """2D OBB: 返回 (L, W, H, ax, center)."""
    xy = p[:, :2]
    xyc = xy - xy.mean(0)
    cov = np.cov(xyc.T)
    ev, vec = np.linalg.eigh(cov)
    ax = vec[:, -1]
    lp = xyc @ ax
    vp = xyc @ np.array([-ax[1], ax[0]])
    L = lp.max() - lp.min()
    W = vp.max() - vp.min()
    H = p[:, 2].max() - p[:, 2].min()
    return L, W, H, ax, xy.mean(0), lp.min(), lp.max(), vp.min(), vp.max()


def run_analysis(path, return_pointclouds=True):
    log = []
    pts, rgb = load_points(path)
    log.append(f"加载 {len(pts):,} 点")

    # 货车区 (先下采样到 1m 网格, 减少内存)
    truck_mask = ((pts[:, 0] > 4.5) & (pts[:, 0] < 27) &
                  (pts[:, 1] > -2.5) & (pts[:, 1] < 7.5))
    truck_idx = np.nonzero(truck_mask)[0]
    if len(truck_idx) > 0:
        tp = pts[truck_idx]
        comb = (np.floor(tp / 0.1).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
        _, uidx = np.unique(comb, return_index=True)
        truck_pts = tp[uidx]
    else:
        truck_pts = np.zeros((0, 3))
    log.append(f"货车区: {len(truck_pts):,} 点 (10cm下采样)")

    # 货物区
    mz = ((pts[:, 0] > 13.2) & (pts[:, 0] < 25.4) &
          (pts[:, 1] > 0.35) & (pts[:, 1] < 6.15) &
          (pts[:, 2] > -1.6) & (pts[:, 2] < -0.15))
    cargo = pts[mz]
    if rgb is not None:
        cargo_rgb = rgb[mz]
        red = ((cargo_rgb[:, 0] > 0.45) & (cargo_rgb[:, 0] > cargo_rgb[:, 1] * 1.5)
               & (cargo_rgb[:, 0] > cargo_rgb[:, 2] * 1.5))
        cargo = cargo[~red]
    log.append(f"货物(剔红): {len(cargo):,} 点")

    low = cargo[(cargo[:, 2] > -1.04) & (cargo[:, 2] < -0.65)]
    up = cargo[(cargo[:, 2] >= -0.65) & (cargo[:, 2] < -0.26)]
    log.append(f"下层 {len(low):,} / 上层 {len(up):,}")

    # 上层聚类 → 3件
    up2 = downsample(up)
    up_lab = DBSCAN(eps=0.08, min_samples=15, n_jobs=-1).fit_predict(up2)
    up_cnt = Counter(up_lab[up_lab >= 0])
    up_main = [cl for cl, n in up_cnt.most_common(3)]
    up_obb = []
    for cl in up_main:
        p = up2[up_lab == cl]
        L, W, H, ax, ctr, lmin, lmax, vmin, vmax = obb(p)
        up_obb.append((cl, p[:, 1].mean(), ax, ctr, lmin, lmax, vmin, vmax))
    up_obb.sort(key=lambda x: x[1])  # 上1=y最小
    log.append(f"上层聚类: {len(up_main)} 件")

    # 下层用上层OBB切
    down_map = {1: 2, 2: 3, 3: 1}  # 下N 对应 上M
    low2 = downsample(low)
    results = []
    all_pieces = []
    colors = {
        "下1": (255, 99, 132), "下2": (255, 159, 64), "下3": (75, 192, 192),
        "上1": (153, 102, 255), "上2": (54, 162, 235), "上3": (255, 205, 86),
    }
    for i, (cl, yc, ax, ctr, lmin, lmax, vmin, vmax) in enumerate(up_obb):
        upN = i + 1
        # 上层
        p_up = up2[up_lab == cl]
        Lu, Wu, Hu, _, _, _, _, _, _ = obb(p_up)
        # 下层 (用上层 OBB 切)
        downN = [k for k, v in down_map.items() if v == upN][0]
        xy_l = low2[:, :2] - ctr
        lp_l = xy_l @ ax
        vp_l = xy_l @ np.array([-ax[1], ax[0]])
        mask = (lp_l >= lmin) & (lp_l <= lmax) & (vp_l >= vmin) & (vp_l <= vmax)
        seg = low2[mask]
        Ld, Wd, Hd, _, _, _, _, _, _ = obb(seg)
        results.append({"name": f"下{downN}", "L": round(Ld, 2), "W": round(Wd, 2),
                        "H": round(Hd, 2), "note": f"用上层{upN}OBB切"})
        results.append({"name": f"上{upN}", "L": round(Lu, 2), "W": round(Wu, 2),
                        "H": round(Hu, 2), "note": "3D聚类"})
        all_pieces.append((f"下{downN}", seg))
        all_pieces.append((f"上{upN}", p_up))

    # 排序: 下1,下2,下3,上1,上2,上3
    order = ["下1", "下2", "下3", "上1", "上2", "上3"]
    pmap = {p: n for p, n in all_pieces}
    pieces = []
    for nm in order:
        p = pmap[nm]
        p_show = thresh(p, 7000, seed=hash(nm) % 1000) if return_pointclouds else np.zeros((0, 3))
        pieces.append({"name": nm, "L": [r["L"] for r in results if r["name"] == nm][0],
                       "W": [r["W"] for r in results if r["name"] == nm][0],
                       "H": [r["H"] for r in results if r["name"] == nm][0],
                       "color": colors[nm], "pts": p_show.tolist()})

    # 货车车身 (展示用) - 货物区之外的货车区点, 先大幅下采样避免内存爆炸
    cargo_mask = ((truck_pts[:, 0] > 13.2) & (truck_pts[:, 0] < 25.4) &
                  (truck_pts[:, 1] > 0.35) & (truck_pts[:, 1] < 6.15))
    body = truck_pts[~cargo_mask]
    # 5cm 下采样车身 (按货物区相邻 5cm 网格)
    if len(body) > 0:
        comb = (np.floor(body / 0.1).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
        _, bidx = np.unique(comb, return_index=True)
        body = body[bidx]
    body = thresh(body, 4000, seed=5) if return_pointclouds else np.zeros((0, 3))

    # 车头 (红色聚类, 货车区内)
    head = None
    if rgb is not None and return_pointclouds:
        from collections import Counter as _C
        from sklearn.cluster import DBSCAN as _DB
        # truck_pts 已下采样, 取其对应的 rgb (按 truck_idx[uidx] 索引)
        truck_rgb = rgb[truck_idx[uidx]] if len(truck_idx) > 0 else np.zeros((0, 3))
        red = (truck_rgb[:, 0] > 0.45) & (truck_rgb[:, 0] > truck_rgb[:, 1] * 1.5) \
            & (truck_rgb[:, 0] > truck_rgb[:, 2] * 1.5) \
            & (truck_pts[:, 2] > -0.6) & (truck_pts[:, 2] < 2.0)
        rp = truck_pts[red]
        if len(rp) > 200:
            rl = _DB(eps=1.0, min_samples=15, n_jobs=-1).fit_predict(rp[:, :2])
            cnt = _C(rl[rl >= 0])
            if cnt:
                best = cnt.most_common(1)[0][0]
                head = rp[rl == best]
                # 头部点云已经小, 不需要稀疏化
                head = thresh(head, 4000, seed=6) if len(head) > 4000 else head
    head_pts = head if head is not None else np.zeros((0, 3))

    # 组装 pieces: 6件工字钢 + 车头 + 车身
    out_pieces = list(pieces)
    out_pieces.append({"name": "车头", "L": None, "W": None, "H": None,
                       "color": (220, 60, 60), "pts": head_pts.tolist() if return_pointclouds else [],
                       "n": int(len(head_pts))})
    out_pieces.append({"name": "车身", "L": None, "W": None, "H": None,
                       "color": (120, 130, 140), "pts": body.tolist() if return_pointclouds else [],
                       "n": int(len(body))})

    return {
        "scene": "钢筋-工字钢",
        "n_pieces": 6,
        "pieces": out_pieces,
        "cargo_overall": {
            "length_m": round(float(cargo[:, 0].max() - cargo[:, 0].min()), 2),
            "width_m": round(float(cargo[:, 1].max() - cargo[:, 1].min()), 2),
            "height_m": round(float(cargo[:, 2].max() - cargo[:, 2].min()), 2),
        },
        "truck_box": [4.5, 27, -2.5, 7.5],
        "dims_rows": [
            {"name": r["name"], "L": r["L"], "W": r["W"], "H": r["H"]} for r in results
        ],
        "log": log,
    }


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
    r = run_analysis(p)
    print(json.dumps({k: v for k, v in r.items() if k != "pieces"}, ensure_ascii=False, indent=2))
