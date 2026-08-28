# -*- coding: utf-8 -*-
"""render_full_scene.py — 全场景 3D 查看器数据 (含所有吨袋).
把所有检测到的吨袋(红) + 全场景环境(灰)渲染, 供用户确认吨袋位置."""
import numpy as np
import laspy
import json, os

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])

# 读吨袋
with open(os.path.join(OUT, "full_bags.json"), "r", encoding="utf-8") as f:
    bags_data = json.load(f)["bags"]

# 场景下采样 15cm (整体渲染用)
comb = (np.floor(pts / 0.15).astype(np.int64) * np.array([10000000, 10000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]
print(f"场景下采样15cm: {len(ds):,} pts")

# 环境: 全部点 (含地面), 抽稀
rng = np.random.RandomState(0)
env = ds[rng.choice(len(ds), min(150000, len(ds)), replace=False)]
print(f"环境(抽稀): {len(env):,} pts")

# 吨袋: 从原场景精确提取每个吨袋聚类
bag_pts_list = []
for b in bags_data:
    cx, cy = b["cx"], b["cy"]
    # 吨袋周围 1.2m
    m = (np.abs(ds[:, 0]-cx) < 0.9) & (np.abs(ds[:, 1]-cy) < 0.9) & (ds[:, 2] > b["zmin"]-0.1) & (ds[:, 2] < b["zmin"]+2.0)
    bpts = ds[m]
    if len(bpts):
        bag_pts_list.append(bpts.tolist())

# 组织输出: 坐标全部相对场景中心
cx0 = (ds[:, 0].min()+ds[:, 0].max())/2
cy0 = (ds[:, 1].min()+ds[:, 1].max())/2
cz0 = ds[:, 2].min()

def shift(arr):
    return [[p[0]-cx0, p[1]-cy0, p[2]-cz0] for p in arr]

result = {
    "meta": {
        "scene": "载货车-全场景",
        "note": "红=检测到的吨袋(17个), 灰=全场景环境(抽稀150k)",
        "n_bags": len(bags_data),
    },
    "env": shift(env),
}
# bags: 直接用坐标+颜色
result["bags"] = []
for b, bpts in zip(bags_data, bag_pts_list):
    if len(bpts):
        result["bags"].append({
            "id": f"bag_{b['cluster']}",
            "dims_cm": [b["L_cm"], b["W_cm"], b["H_cm"]],
            "pts": shift(bpts),
        })

jpath = os.path.join(OUT, "full_scene_data.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False)
print(f"输出 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
print(f"  环境 {len(result['env']):,} + 吨袋组 {len(result['bags'])}")
