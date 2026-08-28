# -*- coding: utf-8 -*-
"""render_truck_band.py — 渲染 0.3-2.5m 高度带(吨袋带) 3D 查看器.
用 colorized 版真实颜色, 让用户亲眼确认这一层有什么."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

# 0.3-2.5m 高度带
sel = (pts[:, 2] > 0.3) & (pts[:, 2] < 2.5)
sub_pts = pts[sel]
sub_rgb = rgb[sel]

# 5cm 下采样
comb = (np.floor(sub_pts / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = sub_pts[idx]
ds_rgb = sub_rgb[idx]
print(f"0.3-2.5m 带: {len(ds):,} pts (5cm)")

# 抽稀到 8 万点
if len(ds) > 80000:
    rng = np.random.RandomState(0)
    sel2 = rng.choice(len(ds), 80000, replace=False)
    ds = ds[sel2]
    ds_rgb = ds_rgb[sel2]
print(f"抽稀后: {len(ds):,} pts")

# 坐标局部化
cx0 = (ds[:, 0].min() + ds[:, 0].max()) / 2
cy0 = (ds[:, 1].min() + ds[:, 1].max()) / 2
cz0 = ds[:, 2].min()
pts_local = [[float(p[0]-cx0), float(p[1]-cy0), float(p[2]-cz0)] for p in ds]
rgb_list = [[float(r[0]), float(r[1]), float(r[2])] for r in ds_rgb]

data = {
    "meta": {
        "scene": "载货车-0.3~2.5m带",
        "note": "真实颜色点云, 0.3-2.5m 高度带(吨袋/货车层)",
        "n_pts": len(pts_local),
        "n_scene_total": len(pts),
    },
    "pts": pts_local,
    "rgb": rgb_list,
}
jpath = os.path.join(OUT, "truck_band_data.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"输出 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
