"""probe_data.py — 一次性数据探测:加载原始 PCD → 5cm 体素下采样 → 缓存。

目的:
1. 解析头部,确认格式/点数/字段
2. 加载原始点云,打印坐标范围(确认 z 是否为高度轴)
3. 5cm 体素下采样,缓存 xyz+rgb 到 output/cache/,后续脚本直接读缓存,
   避免反复解压 575MB 的 binary_compressed PCD
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import open3d as o3d  # noqa: E402

BASE = r"C:\code\coding-test"
SCENES = {
    "载货车": r"Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.pcd",
}
CACHE_DIR = os.path.join(BASE, "measure_demo", "output", "cache")


def parse_header(path):
    with open(path, "rb") as f:
        header = {}
        data_type = None
        while True:
            line = f.readline()
            if not line:
                break
            text = line.decode("ascii", "replace").strip()
            if text.startswith("DATA"):
                data_type = text.split(None, 1)[1]
                break
            key, _, val = text.partition(" ")
            if key not in ("#", ""):
                header[key] = val
    return header, data_type


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    report = {}

    for scene, rel in SCENES.items():
        path = os.path.join(BASE, rel)
        t0 = time.time()
        header, data_type = parse_header(path)
        width = int(header["WIDTH"])
        print(f"[{scene}] header fields: {header.get('FIELDS')}")
        print(f"[{scene}] data type: {data_type}, width: {width}, "
              f"file: {os.path.getsize(path) / 1e6:.0f} MB")

        t0 = time.time()
        pcd = o3d.io.read_point_cloud(path)
        n_raw = len(pcd.points)
        t_load = time.time() - t0
        print(f"[{scene}] loaded {n_raw} points in {t_load:.1f}s "
              f"(has_colors={pcd.has_colors()})")

        pts = np.asarray(pcd.points)
        print(f"[{scene}] bounds X: [{pts[:, 0].min():.1f}, {pts[:, 0].max():.1f}]")
        print(f"[{scene}] bounds Y: [{pts[:, 1].min():.1f}, {pts[:, 1].max():.1f}]")
        print(f"[{scene}] bounds Z: [{pts[:, 2].min():.1f}, {pts[:, 2].max():.1f}]")
        print(f"[{scene}] z percentiles [1,25,50,75,99]: "
              f"{np.percentile(pts[:, 2], [1, 25, 50, 75, 99]).round(2).tolist()}")

        t0 = time.time()
        ds = pcd.voxel_down_sample(voxel_size=0.05)
        n_ds = len(ds.points)
        t_ds = time.time() - t0
        print(f"[{scene}] downsampled 5cm: {n_ds} points in {t_ds:.1f}s")

        cache_path = os.path.join(CACHE_DIR, f"{scene}_ds5cm.pcd")
        o3d.io.write_point_cloud(cache_path, ds, write_ascii=False)
        print(f"[{scene}] cached -> {cache_path} "
              f"({os.path.getsize(cache_path) / 1e6:.1f} MB)")

        report[scene] = {
            "raw_path": path,
            "raw_points": n_raw,
            "ds_points": n_ds,
            "cache": cache_path,
            "bounds": pts.min(0).tolist(),
            "bounds_max": pts.max(0).tolist(),
            "load_s": round(t_load, 1),
            "downsample_s": round(t_ds, 1),
        }

    with open(os.path.join(CACHE_DIR, "probe_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("done")


if __name__ == "__main__":
    main()
