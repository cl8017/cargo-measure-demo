# -*- coding: utf-8 -*-
"""final_viewer.py — 生成最终交付 3D 查看器数据.
红=车头, 蓝=车厢, 绿=28个吨袋(每个独立), 灰=环境(抽稀).
坐标相对车头."""
import json
import os
import numpy as np

OUT = r"C:\code\coding-test\measure_demo\output"

with open(rf"{OUT}\truck_final.json", "r", encoding="utf-8") as f:
    d = json.load(f)

# 吨袋筛选 (车厢段, 1m见方, 高>1.5m)
cargo = d['cargo_blocks']
trucks = []
for b in cargo:
    p = np.array(b['pts'])
    if len(p) < 15:
        continue
    cx, cy = p[:, 0].mean(), p[:, 1].mean()
    L, W, H = b['dims_cm']
    if -16 < cx < -1 and 75 < L < 125 and 75 < W < 125 and H > 150:
        trucks.append(b)

print(f"筛选出吨袋: {len(trucks)} 个")

# 抽稀每块点(每块 ~1500点, 28块 ~4万点, 可接受)
# 环境抽稀到 2 万
env = d['env']
if len(env) > 20000:
    rng = np.random.RandomState(0)
    idx = rng.choice(len(env), 20000, replace=False)
    env = [env[i] for i in idx]
print(f"环境: {len(env)}")

# 车厢/车头抽稀
cab = d['cab']
body = d['body']
for name, arr in [("cab", cab), ("body", body)]:
    if len(arr) > 15000:
        rng = np.random.RandomState(1)
        idx = rng.choice(len(arr), 15000, replace=False)
        if name == "cab":
            cab = [arr[i] for i in idx]
        else:
            body = [arr[i] for i in idx]
print(f"车头: {len(cab)}, 车厢: {len(body)}")

# 吨袋块抽稀到每块 500 点
for b in trucks:
    if len(b['pts']) > 500:
        rng = np.random.RandomState(2)
        idx = rng.choice(len(b['pts']), 500, replace=False)
        b['pts'] = [b['pts'][i] for i in idx]

data = {
    "meta": {
        "scene": "载货车-最终交付",
        "truck_head": d['meta']['truck_head'],
        "note": "红=车头 蓝=车厢 绿=吨袋(28个) 灰=环境",
        "n_bags": len(trucks),
    },
    "cab": cab,
    "body": body,
    "bags": [{"id": b["id"], "dims_cm": b["dims_cm"], "pts": b["pts"]} for b in trucks],
    "env": env,
}
jpath = rf"{OUT}\truck_final_viewer.json"
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"输出 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
