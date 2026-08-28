# -*- coding: utf-8 -*-
"""
detect_trucks_v6.py — 通用货车识别 (多高度扫描法, 不依赖颜色)

核心思想: 货车最本质、不依赖颜色的特征是"车厢底板 = 长窄平面":
  - 长 8-25m, 宽 1.5-4m, 长宽比 > 3
  - 是水平平面(局部 z 方差小)
  - 离地 0.4-2m (货车底盘高度)

方法: 不靠"全场景 z 次峰"(会被货堆抢占), 而是
  **扫描多个候选高度(离地 0.4~2.2m, 步长0.2m)**,
  在每个高度带找长窄水平平面 → 收集所有货车车厢底候选.

对每个候选, 进一步验证:
  - 平面足够大(点数多)
  - 上方有货物(车厢底 + 0.2 ~ +4m 有凸起) → 载货货车
"""
import numpy as np
import os
import json
from collections import defaultdict


def load_points(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".las", ".laz"):
        import laspy
        las = laspy.read(path)
        pts = np.column_stack([las.x, las.y, las.z])
        rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0 \
            if "red" in las.point_format.dimension_names else None
        return pts, rgb
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    rgb = np.asarray(pcd.colors) if pcd.has_colors() else None
    return pts, rgb


def downsample(pts, rgb, voxel=0.05):
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    if rgb is not None:
        return pts[idx], rgb[idx]
    return pts[idx], None


def find_long_narrow_planes(ds, z_ground, z_lo=0.4, z_hi=2.2, z_step=0.2,
                            cell=0.5, min_per_cell=12,
                            min_len=8.0, max_len=25.0,
                            min_w=1.5, max_w=4.0, min_ratio=2.5):
    """
    扫描多个离地高度, 找长窄水平平面(货车车厢底).
    返回平面列表(去重): {bbox, center, length, width, z_floor, pts}
    """
    from scipy import ndimage
    found = []
    z_levels = np.arange(z_lo, z_hi, z_step)
    for z_off in z_levels:
        zc = z_ground + z_off
        band = ds[(ds[:, 2] > zc - 0.15) & (ds[:, 2] < zc + 0.15)]
        if len(band) < 100:
            continue
        x0, y0 = band[:, 0].min(), band[:, 1].min()
        gx = np.floor((band[:, 0] - x0) / cell).astype(int)
        gy = np.floor((band[:, 1] - y0) / cell).astype(int)
        cells = defaultdict(list)
        for i in range(len(band)):
            cells[(gx[i], gy[i])].append(i)
        ngx, ngy = gx.max() + 1, gy.max() + 1
        # grid[gy, gx] (行=y, 列=x), 与 nonzero 的 (ys, xs) 对应
        grid = np.zeros((ngy, ngx), dtype=bool)
        for (cx, cy), idxs in cells.items():
            # 水平: z 方差小
            if len(idxs) >= 4 and band[idxs, 2].var() < 0.03:
                grid[cy, cx] = len(idxs) > min_per_cell
        labeled, n = ndimage.label(grid)
        for i in range(1, n + 1):
            ys, xs = np.nonzero(labeled == i)
            # xs 是列(对应 gx), ys 是行(对应 gy)
            Lx = (xs.max() - xs.min() + 1) * cell
            Ly = (ys.max() - ys.min() + 1) * cell
            L, W = max(Lx, Ly), min(Lx, Ly)
            npts = sum(len(cells[(int(xs[j]), int(ys[j]))]) for j in range(len(xs)))
            if not (min_len < L < max_len and min_w < W < max_w and L / max(W, 0.1) > min_ratio):
                continue
            if npts < 300:
                continue
            found.append({
                "bbox": [x0 + xs.min()*cell, x0 + (xs.max()+1)*cell,
                         y0 + ys.min()*cell, y0 + (ys.max()+1)*cell,
                         zc - 0.15, zc + 0.15],
                "center": [x0 + (xs.min()+xs.max())/2*cell + cell/2,
                           y0 + (ys.min()+ys.max())/2*cell + cell/2],
                "length_m": round(float(L), 2),
                "width_m": round(float(W), 2),
                "z_floor": round(float(zc), 2),
                "pts": int(npts),
                "orientation": "x" if Lx > Ly else "y",
            })

    # 去重: 同一个平面在不同 z 高度可能重复, 按中心距离合并
    dedup = []
    for f in found:
        dup = False
        for d in dedup:
            if np.hypot(f["center"][0]-d["center"][0], f["center"][1]-d["center"][1]) < 3:
                dup = True
                break
        if not dup:
            dedup.append(f)
    return dedup


def detect_trucks(pts, rgb=None, params=None):
    P = {"voxel_m": 0.05, "cargo_z_offset": 0.2, "cargo_max_h": 6.0, "margin": 1.5}
    P.update(params or {})

    ds, ds_rgb = downsample(pts, rgb, P["voxel_m"])
    print(f"[1] 下采样: {len(ds):,} pts")

    hist, edges = np.histogram(ds[:, 2], bins=60)
    z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2
    print(f"[2] 地面 z = {z_ground:.2f}")

    planes = find_long_narrow_planes(ds, z_ground)
    print(f"[3] 长窄平面(货车车厢底候选): {len(planes)} 个")
    for p in planes:
        print(f"    L={p['length_m']}m W={p['width_m']}m z_floor={p['z_floor']} "
              f"@({p['center'][0]:.1f},{p['center'][1]:.1f})")

    if not planes:
        return {"truck_found": False}

    trucks = []
    for si, p in enumerate(planes):
        bbox = p["bbox"]
        m = P["margin"]
        in_box = ((ds[:, 0] > bbox[0] - m) & (ds[:, 0] < bbox[1] + m)
                  & (ds[:, 1] > bbox[2] - m) & (ds[:, 1] < bbox[3] + m))
        # 车身
        body = ds[in_box & (ds[:, 2] > z_ground + 0.35) & (ds[:, 2] < p["z_floor"] + 0.5)]
        # 货物
        cargo = ds[in_box & (ds[:, 2] > p["z_floor"] + P["cargo_z_offset"])
                   & (ds[:, 2] < p["z_floor"] + P["cargo_max_h"])]
        cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
               cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
        print(f"[4] 货车{si+1}: 车身{len(body):,} 货物{len(cargo):,}")
        trucks.append({
            "id": f"truck{si+1}",
            "center": p["center"],
            "length_m": p["length_m"],
            "width_m": p["width_m"],
            "z_floor": p["z_floor"],
            "body_pts": body.tolist(),
            "cargo_pts": cargo.tolist(),
            "cargo_bbox": cb,
            "cargo_count": int(len(cargo)),
        })
    return {"truck_found": True, "n_trucks": len(trucks), "trucks": trucks,
            "z_ground": round(float(z_ground), 2)}


def main():
    import sys
    las_in = sys.argv[1] if len(sys.argv) > 1 else r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else r"C:\code\coding-test\measure_demo\output"
    print(f"=== 货车识别 v6 (多高度扫描): {os.path.basename(las_in)} ===")
    pts, rgb = load_points(las_in)
    print(f"加载: {len(pts):,} pts")
    result = detect_trucks(pts, rgb)
    name = os.path.splitext(os.path.basename(las_in))[0]
    jpath = os.path.join(out_dir, f"v6_{name}.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果 -> {jpath}")


if __name__ == "__main__":
    main()
