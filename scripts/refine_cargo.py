# -*- coding: utf-8 -*-
"""refine_cargo.py — 精准剔除车厢挡板(前挡板+侧板边缘), 只留真货物.
基于分析:
  货物主体 x ≤ -3.25 (x -4.5~-3.25 密度均匀)
  前挡板 x -3.0~-2.5 (密度暴增 980→2155)
  货物主区 y -2.2~0.3; y>0.3 是侧板/边缘(窄段)
"""
import json
import numpy as np
import os

OUT = r"C:\code\coding-test\measure_demo\output"

with open(rf"{OUT}\target_truck_fixed.json", "r", encoding="utf-8") as f:
    d = json.load(f)

cargo = np.array(d['cargo'])
print(f"原始货物: {len(cargo):,}")

# 1. 剔除前挡板: x > -3.25
c1 = cargo[cargo[:,0] <= -3.25]
print(f"剔除前挡板(x>-3.25): {len(c1):,}")

# 2. 剔除侧板/边缘: 保留 y 主区 (-2.2 ~ 0.5)
c2 = c1[c1[:,1] <= 0.5]
print(f"剔除侧板边缘(y>0.5): {len(c2):,}")

# 3. 最终
cargo_clean = c2
print(f"\n最终货物: {len(cargo_clean):,}")
if len(cargo_clean):
    bbox = [cargo_clean[:,0].min(), cargo_clean[:,0].max(),
            cargo_clean[:,1].min(), cargo_clean[:,1].max(),
            cargo_clean[:,2].min(), cargo_clean[:,2].max()]
    print(f"bbox: x[{bbox[0]:.1f},{bbox[1]:.1f}] y[{bbox[2]:.1f},{bbox[3]:.1f}] z[{bbox[4]:.2f},{bbox[5]:.2f}]")
    print(f"尺寸: {bbox[1]-bbox[0]:.1f}m x {bbox[3]-bbox[2]:.1f}m x {bbox[5]-bbox[4]:.2f}m")

# 保存
d['cargo'] = cargo_clean.tolist()
d['cargo_bbox'] = ([cargo_clean[:,0].min(), cargo_clean[:,0].max(),
                    cargo_clean[:,1].min(), cargo_clean[:,1].max(),
                    cargo_clean[:,2].min(), cargo_clean[:,2].max()]
                   if len(cargo_clean) else None)
d['meta']['fixes'] = [
    "货物: 剔除车头端x>-2.5(车头/连接处/挡板)",
    "货物: 限高 z<1.5m (吨袋高度)",
    "车身: 剔除地面点 z<-1.39",
    "货物: 剔除前挡板 x>-3.25 (密度暴增段)",
    "货物: 剔除侧板边缘 y>0.5",
]
jpath = rf"{OUT}\target_truck_refined.json"
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(d, f, ensure_ascii=False)
print(f"\n保存 -> {jpath}")
