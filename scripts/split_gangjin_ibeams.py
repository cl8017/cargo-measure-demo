# -*- coding: utf-8 -*-
"""
split_gangjin_ibeams.py — 工字钢单体化分割 + 尺寸测量.
用户确认: 2层, 每层3件沿 y 并排, 每件贯穿车厢长(x).
  层: z 分 2 层 (下层 z<-0.6, 上层 z>=-0.6)
  每层: y 分 3 件 (y 0.4~6.1 → 3 段, 每件 ~1.9m)
每件测量: 长(x) × 宽(y) × 高(z)
"""
import json
import numpy as np
import os

OUT = r"C:\code\coding-test\measure_demo\output"

with open(rf"{OUT}\gangjin_final9.json", "r", encoding="utf-8") as f:
    d = json.load(f)

cargo = np.array(d['cargo'])
print(f"货物: {len(cargo):,} pts")
print(f"bbox: x[{cargo[:,0].min():.2f},{cargo[:,0].max():.2f}] "
      f"y[{cargo[:,1].min():.2f},{cargo[:,1].max():.2f}] "
      f"z[{cargo[:,2].min():.2f},{cargo[:,2].max():.2f}]")

# ===== 1. z 分层 (2层) =====
# 从 z 直方图: 下层主峰 z≈-0.85, 上层主峰 z≈-0.45. 分界 ~-0.6
z_split = -0.6
low_layer = cargo[cargo[:,2] < z_split]
up_layer = cargo[cargo[:,2] >= z_split]
print(f"\n层分界 z={z_split}")
print(f"下层: {len(low_layer):,}  z[{low_layer[:,2].min():.2f},{low_layer[:,2].max():.2f}]")
print(f"上层: {len(up_layer):,}  z[{up_layer[:,2].min():.2f},{up_layer[:,2].max():.2f}]")

# ===== 2. 每层内沿 y 分 3 件 =====
def split_y_3(layer, tag):
    """沿 y 均匀分 3 段, 每段测尺寸."""
    y0, y1 = layer[:,1].min(), layer[:,1].max()
    w = (y1 - y0) / 3
    pieces = []
    for i in range(3):
        seg = layer[(layer[:,1] >= y0 + i*w) & (layer[:,1] < y0 + (i+1)*w)]
        if len(seg) < 100:
            continue
        L = seg[:,0].max() - seg[:,0].min()
        W = seg[:,1].max() - seg[:,1].min()
        H = seg[:,2].max() - seg[:,2].min()
        # 每件的实际尺寸 (x 是长度, y 是宽度, z 是高度)
        # 注意: 每件贯穿车厢长, 但可能只覆盖部分 x. 用实际点范围.
        pieces.append({
            "layer": tag, "piece": i+1,
            "n": int(len(seg)),
            "y_range": [round(y0+i*w, 2), round(y0+(i+1)*w, 2)],
            "length_m": round(L, 2),   # x 方向
            "width_m": round(W, 2),    # y 方向
            "height_m": round(H, 2),   # z 方向
            "x_range": [round(seg[:,0].min(),2), round(seg[:,0].max(),2)],
        })
    return pieces

print("\n===== 分割结果 =====")
all_pieces = []
all_pieces += split_y_3(low_layer, "下层")
all_pieces += split_y_3(up_layer, "上层")

for p in all_pieces:
    print(f"  {p['layer']} 件{p['piece']}: {p['length_m']}m(x) x {p['width_m']}m(y) x {p['height_m']}m(z)  "
          f"y[{p['y_range'][0]},{p['y_range'][1]}] x[{p['x_range'][0]},{p['x_range'][1]}] n={p['n']}")

# ===== 3. 输出 =====
result = {
    "scene": "钢筋-工字钢单体化",
    "n_total": len(all_pieces),
    "structure": "2层 × 3件/层 (沿y并排, 贯穿车厢长)",
    "pieces": all_pieces,
}
jpath = os.path.join(OUT, "gangjin_pieces.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> {jpath}")
