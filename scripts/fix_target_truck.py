# -*- coding: utf-8 -*-
"""fix_target_truck.py — 修正目标货车: 剔除车头/连接处/挡板混入货物的点, 剔除地面误标车身.
基于分析:
  货物 z>1.5 的高点全在 x[-1.2,0.8](车头端) → 剔除
  真吨袋在 x[-15,-3], z 0~1.3
  车身 z<-1.4 是地面 → 剔除地面
"""
import json
import numpy as np
import os

OUT = r"C:\code\coding-test\measure_demo\output"

with open(rf"{OUT}\target_truck_final.json", "r", encoding="utf-8") as f:
    d = json.load(f)

head = np.array(d['head'])
body = np.array(d['body'])
cargo = np.array(d['cargo'])
z_ground = d['meta']['z_ground']  # -1.69 (相对坐标已减车头, z 未变)
z_floor = d['meta']['z_floor']    # -0.55

# ============ 1. 修正货物 ============
# 车头端 = x > -2.5 (相对车头0), 这部分是车头+连接处+挡板, 剔除
# 真货物 = x < -2.5 (车厢主体), 且高度 < 1.5m (吨袋约1m)
print("=== 修正货物 ===")
print(f"原始货物: {len(cargo):,} pts")
cargo_clean = cargo[(cargo[:,0] < -2.5) & (cargo[:,2] < 1.5)]
print(f"剔除车头端(x>-2.5) + 限高(z<1.5) 后: {len(cargo_clean):,} pts")
if len(cargo_clean):
    print(f"货物 bbox: x[{cargo_clean[:,0].min():.1f},{cargo_clean[:,0].max():.1f}] "
          f"y[{cargo_clean[:,1].min():.1f},{cargo_clean[:,1].max():.1f}] "
          f"z[{cargo_clean[:,2].min():.2f},{cargo_clean[:,2].max():.2f}]")

# ============ 2. 修正车身 ============
# 剔除地面点 (z < z_ground + 0.3, 即 z < -1.39)
print(f"\n=== 修正车身 ===")
print(f"原始车身: {len(body):,} pts")
body_clean = body[body[:,2] >= -1.39]
print(f"剔除地面点(z<-1.39) 后: {len(body_clean):,} pts")
print(f"车身 bbox: x[{body_clean[:,0].min():.1f},{body_clean[:,0].max():.1f}] "
      f"y[{body_clean[:,1].min():.1f},{body_clean[:,1].max():.1f}] "
      f"z[{body_clean[:,2].min():.2f},{body_clean[:,2].max():.2f}]")

# ============ 3. 保存修正结果 ============
data = {
    "meta": {
        "scene": "目标货车-修正版",
        "head": d['meta']['head'],
        "z_ground": z_ground, "z_floor": z_floor,
        "note": "红=车头 蓝=车身(剔地面) 绿=货物(剔车头端+限高)",
        "fixes": [
            "货物: 剔除车头端x>-2.5(车头/连接处/挡板)",
            "货物: 限高 z<1.5m (吨袋高度)",
            "车身: 剔除地面点 z<-1.39",
        ],
    },
    "head": head.tolist(),
    "body": body_clean.tolist(),
    "cargo": cargo_clean.tolist(),
    "cargo_bbox": ([cargo_clean[:,0].min(), cargo_clean[:,0].max(),
                    cargo_clean[:,1].min(), cargo_clean[:,1].max(),
                    cargo_clean[:,2].min(), cargo_clean[:,2].max()]
                   if len(cargo_clean) else None),
}
jpath = rf"{OUT}\target_truck_fixed.json"
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"\n保存 -> {jpath}")

# ============ 4. 货物密度分析 (确认吨袋排布) ============
if len(cargo_clean):
    from collections import Counter
    cell = 0.5
    x0, y0 = cargo_clean[:,0].min(), cargo_clean[:,1].min()
    gx = np.floor((cargo_clean[:,0]-x0)/cell).astype(int)
    gy = np.floor((cargo_clean[:,1]-y0)/cell).astype(int)
    grid = Counter(zip(gx, gy))
    dense = {k:v for k,v in grid.items() if v>20}
    print(f"\n货物 0.5m 高密度格: {len(dense)} 个")
    # 按 y 排 (看吨袋排布)
    yrows = Counter()
    for (gxx, gyy), v in dense.items():
        yrows[gyy] += v
    print("货物按 y 分布 (吨袋排列):")
    for yy in sorted(yrows):
        print(f"  y≈{y0+yy*cell+0.25:5.2f}: {yrows[yy]:>5} pts")
