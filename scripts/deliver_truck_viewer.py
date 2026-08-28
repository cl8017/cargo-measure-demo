# -*- coding: utf-8 -*-
"""deliver_truck_viewer.py — 生成最终交付: 货车+货物分开着色的 3D 查看器.
- 车头: 红色
- 车厢: 蓝色  
- 货物: 绿色(并按 1m 网格分块, 显示每个吨袋)
- 环境: 灰色(抽稀)
"""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

HX, HY = 18.2, -0.3  # 车头

# 读已剪出的车体
with open(os.path.join(OUT, "truck_cutout.json"), "r", encoding="utf-8") as f:
    cut = json.load(f)

cab = np.array(cut["cab"])
body = np.array(cut["body"])
cargo = np.array(cut["cargo"])

# 货物分块: 用 1.0m 网格在 x-y 平面分割 (吨袋 ~1m, 2排x10个)
# 每个 1m 网格 = 1 个吨袋 (软吨袋贴紧但顶部有鼓包)
cargo_blocks = []
if len(cargo):
    cell = 1.0
    cx0, cy0 = cargo[:, 0].min(), cargo[:, 1].min()
    gx = np.floor((cargo[:, 0] - cx0) / cell).astype(int)
    gy = np.floor((cargo[:, 1] - cy0) / cell).astype(int)
    # 按网格分组
    from collections import defaultdict
    groups = defaultdict(list)
    for i in range(len(cargo)):
        groups[(gx[i], gy[i])].append(i)
    print(f"货物网格块: {len(groups)} 个")
    for (kxx, kyy), idxs in sorted(groups.items()):
        c = cargo[idxs]
        if len(c) < 20:
            continue
        L = c[:,0].max() - c[:,0].min()
        W = c[:,1].max() - c[:,1].min()
        H = c[:,2].max() - c[:,2].min()
        cargo_blocks.append({
            "id": f"cargo{len(cargo_blocks)+1}",
            "dims_cm": [round(L*100), round(W*100), round(H*100)],
            "center": [round(float(c[:,0].mean()),2), round(float(c[:,1].mean()),2)],
            "pts": c.tolist(),
        })
        print(f"  块{len(cargo_blocks)}: {L:.1f}x{W:.1f}x{H:.1f}m @({c[:,0].mean():.1f},{c[:,1].mean():.1f})")

# 环境: 场景 0.1-4m 带, 排除车体附近
env_sel = (np.abs(pts[:,0]-HX) < 40) & (np.abs(pts[:,1]-HY) < 20) & (pts[:,2] > 0.1) & (pts[:,2] < 4.0)
env = pts[env_sel]
# 排除车体范围
in_truck = (env[:,0] > 3.0) & (env[:,0] < 17.0) & (env[:,1] > -3.0) & (env[:,1] < 3.0)
env = env[~in_truck]
if len(env) > 30000:
    rng = np.random.RandomState(7)
    env = env[rng.choice(len(env), 30000, replace=False)]
print(f"\n环境(抽稀): {len(env)} pts")

# 输出数据 (相对车头)
def rel(a):
    return [[float(p[0]-HX), float(p[1]-HY), float(p[2])] for p in a]

data = {
    "meta": {
        "scene": "载货车-最终",
        "truck_head": [HX, HY],
        "note": "红=车头 蓝=车厢 绿=货物块 灰=环境",
        "n_blocks": len(cargo_blocks),
    },
    "cab": rel(cab),
    "body": rel(body),
    "cargo_blocks": [{"id": b["id"], "dims_cm": b["dims_cm"], "pts": rel(b["pts"])} for b in cargo_blocks],
    "env": rel(env),
}
jpath = os.path.join(OUT, "truck_final.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"输出 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
