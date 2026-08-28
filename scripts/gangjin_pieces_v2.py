# -*- coding: utf-8 -*-
"""
gangjin_pieces_v2.py — 钢筋货物 6 件分割 (v2, 剔底部车轮/车厢).
修正: 货物 z 下界 -1.0 (去掉车厢底板/车轮 z[-1.32,-1.0]).
用户确认: 每层 3 件沿斜条方向, 上下层从中间分.
方法:
  1. 分层: z<-0.72 下层, z>=-0.72 上层
  2. 每层内沿 y 分 3 件 (工字钢并排, 每件贯穿 x)
  3. 每件测长宽高
"""
import numpy as np
import laspy
import json, os
from collections import defaultdict

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

# 货物区: x[13.2,25.4] y[0.35,6.15] z[-1.0,-0.18] (剔底板/车轮)
cargo_mask = ((pts[:,0]>13.2)&(pts[:,0]<25.4)&(pts[:,1]>0.35)&(pts[:,1]<6.15)
              & (pts[:,2]>-1.0)&(pts[:,2]<-0.18))
cargo = pts[cargo_mask]
cargo_rgb = rgb[cargo_mask]
print(f"货物(剔底板): {len(cargo):,}")

# 剔除红点(车头残点)
red = (cargo_rgb[:,0]>0.45)&(cargo_rgb[:,0]>cargo_rgb[:,1]*1.5)&(cargo_rgb[:,0]>cargo_rgb[:,2]*1.5)
cargo = cargo[~red]
print(f"剔红后: {len(cargo):,}")

# 下采样 (5cm 已够)
comb = (np.floor(cargo/0.05).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
_, idx = np.unique(comb, return_index=True)
cargo = cargo[idx]
print(f"下采样后: {len(cargo):,}")

# ===== 分层 =====
z_split = -0.72
low = cargo[cargo[:,2] < z_split]
up = cargo[cargo[:,2] >= z_split]
print(f"下层(z<-0.72): {len(low):,}  上层(z>=-0.72): {len(up):,}")

# ===== 每层沿 y 分 3 件 =====
def split_y3(layer, tag):
    y0, y1 = layer[:,1].min(), layer[:,1].max()
    w = (y1 - y0) / 3
    pieces = []
    for i in range(3):
        seg = layer[(layer[:,1] >= y0+i*w) & (layer[:,1] < y0+(i+1)*w)]
        if len(seg) < 100:
            continue
        L = seg[:,0].max()-seg[:,0].min()
        W = seg[:,1].max()-seg[:,1].min()
        H = seg[:,2].max()-seg[:,2].min()
        pieces.append({"layer": tag, "piece": i+1, "n": int(len(seg)),
                       "length_m": round(L,2), "width_m": round(W,2), "height_m": round(H,2),
                       "y_range": [round(y0+i*w,2), round(y0+(i+1)*w,2)]})
    return pieces

all_pieces = split_y3(low, "下层") + split_y3(up, "上层")
print("\n===== 6 件分割结果 =====")
for p in all_pieces:
    print(f"  {p['layer']}件{p['piece']}: {p['length_m']}m x {p['width_m']}m x {p['height_m']}m  n={p['n']}")

# 保存
result = {"scene": "钢筋-工字钢6件(剔底板)", "n_total": len(all_pieces),
          "z_split": z_split, "z_bottom": -1.0, "pieces": all_pieces}
with open(os.path.join(OUT, "gangjin_pieces_v2.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> gangjin_pieces_v2.json")
