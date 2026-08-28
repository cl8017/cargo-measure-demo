# -*- coding: utf-8 -*-
"""
cut_cargo_by_bay.py — 约束场景演示: 给定车位中心, 自动切出货车+货物.

适用场景: 货车停在已知车位 (称重区/检测区), 输入车位中心坐标 (x, y),
自动:
  1. 在车位范围内找地面 z
  2. 找车厢底 (离地 0.4-2m 的 z 次峰)
  3. 车厢底长窄平面 → 货车定位
  4. 车身 (蓝) / 货物 (绿) 分离
  5. 输出 车身+货物点云 + 货物尺寸 + 3D 查看器数据

演示用: 已知车位, 快速可靠的货车+货物分离.
"""
import numpy as np
import os
import json
import argparse
from collections import defaultdict
from scipy import ndimage


def load_points(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".las", ".laz"):
        import laspy
        las = laspy.read(path)
        return np.column_stack([las.x, las.y, las.z])
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(path).points)


def downsample(pts, voxel=0.05):
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]


def cut_cargo(pts, bay_center, bay_half=(12, 5), voxel=0.05):
    """
    在车位内切货车+货物.
    bay_center: (x, y) 车位中心
    bay_half: (半长, 半宽) 车位范围
    返回 dict {truck_found, body, cargo, cargo_bbox, z_floor, ...}
    """
    cx, cy = bay_center
    hlx, hly = bay_half

    # 车位内点
    in_bay = ((np.abs(pts[:, 0] - cx) < hlx) & (np.abs(pts[:, 1] - cy) < hly))
    bay = pts[in_bay]
    if len(bay) < 1000:
        return {"truck_found": False, "reason": "bay empty"}

    ds = downsample(bay, voxel)
    print(f"[1] 车位内: {len(bay):,} pts, 下采样 {len(ds):,}")

    # 地面 (车位内 z 主峰)
    hist, edges = np.histogram(ds[:, 2], bins=50)
    z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2
    print(f"[2] 地面 z = {z_ground:.2f}")

    # 离地物体
    off = ds[ds[:, 2] > z_ground + 0.3]
    print(f"[3] 离地: {len(off):,} pts")

    # 车厢底: 离地 0.4-2m z 次峰
    low = off[(off[:, 2] < z_ground + 2.5)]
    if len(low) < 100:
        return {"truck_found": False, "reason": "no cargo floor"}
    hist2, edges2 = np.histogram(low[:, 2], bins=25)
    pk = int(np.argmax(hist2))
    z_floor = (edges2[pk] + edges2[pk+1])/2
    print(f"[4] 车厢底 z = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")

    # 车厢底长窄平面: 0.5m 网格, 找长条
    cell = 0.5
    band = off[(off[:, 2] > z_floor - 0.2) & (off[:, 2] < z_floor + 0.2)]
    if len(band) < 200:
        # 可能货物堆到车厢底, 用稍高一点
        band = off[(off[:, 2] > z_floor - 0.05) & (off[:, 2] < z_floor + 0.45)]
    print(f"[5] 车厢底带: {len(band):,} pts")

    x0, y0 = band[:, 0].min(), band[:, 1].min()
    gx = np.floor((band[:, 0]-x0)/cell).astype(int)
    gy = np.floor((band[:, 1]-y0)/cell).astype(int)
    cells = defaultdict(list)
    for i in range(len(band)):
        cells[(gx[i], gy[i])].append(i)
    ngx, ngy = gx.max()+1, gy.max()+1
    grid = np.zeros((ngy, ngx), dtype=bool)
    for (cx2, cy2), idxs in cells.items():
        if len(idxs) >= 5 and band[idxs, 2].var() < 0.05:
            grid[cy2, cx2] = True
    labeled, n = ndimage.label(grid)

    # 找最长平面 (货车车厢底)
    best = None
    for i in range(1, n+1):
        ys, xs = np.nonzero(labeled == i)
        Lx = (xs.max()-xs.min()+1)*cell
        Ly = (ys.max()-ys.min()+1)*cell
        L, W = max(Lx, Ly), min(Lx, Ly)
        npts = sum(len(cells[(int(xs[j]), int(ys[j]))]) for j in range(len(xs)))
        if npts < 200:
            continue
        if 6 < L < 25 and 1.5 < W < 4.5:
            if best is None or npts > best[0]:
                best = (npts, L, W, x0+xs.min()*cell, y0+ys.min()*cell,
                        x0+(xs.max()+1)*cell, y0+(ys.max()+1)*cell, z_floor)

    if best is None:
        # 退而求其次: 最长平面(不严格限宽)
        for i in range(1, n+1):
            ys, xs = np.nonzero(labeled == i)
            Lx = (xs.max()-xs.min()+1)*cell
            Ly = (ys.max()-ys.min()+1)*cell
            npts = sum(len(cells[(int(xs[j]), int(ys[j]))]) for j in range(len(xs)))
            if npts > 200 and best is None or (best and npts > best[0] and max(Lx,Ly) > 6):
                best = (npts, max(Lx,Ly), min(Lx,Ly), x0+xs.min()*cell, y0+ys.min()*cell,
                        x0+(xs.max()+1)*cell, y0+(ys.max()+1)*cell, z_floor)

    if best is None:
        return {"truck_found": False, "reason": "no truck floor plane"}

    npts, L, W, xmin, ymin, xmax, ymax, zf = best
    print(f"[6] 车厢底平面: {L:.1f}x{W:.1f}m @({(xmin+xmax)/2:.1f},{(ymin+ymax)/2:.1f})")

    # 车身 + 货物
    m = 1.5
    in_box = ((ds[:,0] > xmin-m) & (ds[:,0] < xmax+m)
              & (ds[:,1] > ymin-m) & (ds[:,1] < ymax+m))
    body = ds[in_box & (ds[:,2] > z_ground+0.3) & (ds[:,2] < zf+0.5)]
    cargo = ds[in_box & (ds[:,2] > zf+0.2) & (ds[:,2] < zf+6.0)]
    print(f"[7] 车身{len(body):,} 货物{len(cargo):,}")

    cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
           cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
    if cb:
        print(f"[8] 货物尺寸: {cb[1]-cb[0]:.1f}m x {cb[3]-cb[2]:.1f}m x {cb[5]-cb[4]:.2f}m")

    return {
        "truck_found": True,
        "bay_center": [cx, cy],
        "z_ground": round(float(z_ground), 2),
        "z_floor": round(float(zf), 2),
        "truck_len": round(float(L), 2),
        "truck_w": round(float(W), 2),
        "truck_center": [(xmin+xmax)/2, (ymin+ymax)/2],
        "body": body.tolist(),
        "cargo": cargo.tolist(),
        "cargo_bbox": cb,
        "cargo_count": int(len(cargo)),
    }


def main():
    ap = argparse.ArgumentParser(description="约束场景: 给定车位切货车+货物")
    ap.add_argument("las", help="点云文件")
    ap.add_argument("--x", type=float, required=True, help="车位中心 x")
    ap.add_argument("--y", type=float, required=True, help="车位中心 y")
    ap.add_argument("--hl", type=float, default=12, help="车位半长")
    ap.add_argument("--hw", type=float, default=5, help="车位半宽")
    ap.add_argument("--out", default=None, help="输出目录")
    args = ap.parse_args()

    print(f"=== 约束场景切割: {os.path.basename(args.las)} @车位({args.x},{args.y}) ===")
    pts = load_points(args.las)
    print(f"加载: {len(pts):,} pts")
    result = cut_cargo(pts, (args.x, args.y), (args.hl, args.hw))

    if not result["truck_found"]:
        print(f"[!] 未找到货车: {result.get('reason')}")
        return

    out_dir = args.out or os.path.join(os.path.dirname(args.las), "..", "..", "measure_demo", "output")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # 挡板剔除 (约束场景: 货物沿长轴两端密度突变 = 挡板, 剔除)
    cargo = np.array(result["cargo"])
    if len(cargo):
        bbox = result["cargo_bbox"]
        Lx = bbox[1] - bbox[0]
        Ly = bbox[3] - bbox[2]
        orient = "x" if Lx > Ly else "y"
        if orient == "x":
            xs = cargo[:, 0]
            edges = np.linspace(xs.min(), xs.max(), 21)
            dens = np.histogram(xs, bins=edges)[0]
            avg = dens.mean()
            cut_hi = xs.max()
            for i in range(20, 0, -1):
                if dens[i-1] > avg * 1.8 and i >= 3:
                    cut_hi = edges[i-1]
                    break
            cargo = cargo[cargo[:, 0] <= cut_hi]
            # 侧板: y 边缘 5% 剔除
            y0, y1 = cargo[:, 1].min(), cargo[:, 1].max()
            yspan = y1 - y0
            if yspan > 2.0:
                ylo = y0 + yspan * 0.05
                yhi = y1 - yspan * 0.05
                cargo = cargo[(cargo[:, 1] >= ylo) & (cargo[:, 1] <= yhi)]
        result["cargo"] = cargo.tolist()
        result["cargo_bbox"] = ([cargo[:,0].min(), cargo[:,0].max(),
                                 cargo[:,1].min(), cargo[:,1].max(),
                                 cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
        result["cargo_count"] = int(len(cargo))
        if len(cargo):
            cb = result["cargo_bbox"]
            print(f"[9] 剔挡板后货物: {len(cargo):,}  "
                  f"{cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m")

    name = os.path.splitext(os.path.basename(args.las))[0]
    jpath = os.path.join(out_dir, f"bay_{name}.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果 -> {jpath}")


if __name__ == "__main__":
    main()
