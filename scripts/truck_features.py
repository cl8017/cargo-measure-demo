# -*- coding: utf-8 -*-
"""truck_features.py — 分析当前场景货车的几何特征, 为"货车识别"提炼可复用特征集.
目标: 用纯几何(不依赖颜色)描述货车, 供跨场景复用."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

HX, HY = 18.2, -0.3  # 红色车头

# 货车 bbox (之前聚类得到): x 3.5-16.2, y -2.2-1.5, 相对车头 x -14.7~-2, y -1.9~1.8
# 取完整货车区做特征分析
sel = (np.abs(pts[:,0]-HX) < 16) & (np.abs(pts[:,1]-HY) < 4.5) & (pts[:,2] > -2.5) & (pts[:,2] < 4)
sub = pts[sel]
sub_rgb = rgb[sel]

# 5cm 下采样
comb = (np.floor(sub / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = sub[idx]
ds_rgb = sub_rgb[idx]

# 相对车头坐标
rel = ds.copy()
rel[:, 0] -= HX
rel[:, 1] -= HY

print(f"货车区(相对车头): {len(rel):,} pts (5cm)")
print(f"bbox: x [{rel[:,0].min():.1f}, {rel[:,0].max():.1f}]  "
      f"y [{rel[:,1].min():.1f}, {rel[:,1].max():.1f}]  "
      f"z [{rel[:,2].min():.2f}, {rel[:,2].max():.2f}]")

# ============ 特征 1: 车体长条比 ============
L = rel[:,0].max() - rel[:,0].min()  # 沿 x
W = rel[:,1].max() - rel[:,1].min()
print(f"\n[特征1] 长条比: L={L:.1f}m W={W:.1f}m ratio={L/max(W,0.1):.1f} (货车>3)")

# ============ 特征 2: 车厢底平面 (低 z 平坦区) ============
# 沿 x 每段看 z 分布, 找车厢底
print(f"\n[特征2] 沿 x 每 1m 段 z 分布 (找车厢底平面):")
for xs in np.arange(rel[:,0].min(), rel[:,0].max(), 1.0):
    seg = rel[(rel[:,0] > xs) & (rel[:,0] < xs+1)]
    if len(seg) < 100:
        continue
    zs = seg[:, 2]
    # z 直方图主峰
    hist, edges = np.histogram(zs, bins=20)
    peak = int(np.argmax(hist))
    z_peak = (edges[peak] + edges[peak+1]) / 2
    # 平坦度: 主峰占比
    peak_share = hist[peak] / len(seg) * 100
    print(f"  x[{xs:5.1f},{xs+1:5.1f}]: n={len(seg):>6,}  z主峰={z_peak:5.2f}m  峰占比={peak_share:.0f}%")

# ============ 特征 3: 车头 vs 车厢 高度差 ============
print(f"\n[特征3] 车头区(x>-3) vs 车厢区(x<-3) 高度对比:")
cab = rel[rel[:,0] > -3]
body = rel[rel[:,0] <= -3]
for name, a in [("车头区", cab), ("车厢区", body)]:
    print(f"  {name}: n={len(a):,}  z [{a[:,2].min():.2f},{a[:,2].max():.2f}]  "
          f"z中位={np.median(a[:,2]):.2f}  z90={np.percentile(a[:,2],90):.2f}")

# ============ 特征 4: 车轮/底盘 (两侧低点) ============
print(f"\n[特征4] 车体两侧最低 z (轮子/底盘):")
# 沿 x 找两侧(y 极值)的最低 z
for xs in np.arange(rel[:,0].min()+0.5, rel[:,0].max()-0.5, 2.0):
    seg = rel[(rel[:,0] > xs) & (rel[:,0] < xs+2)]
    if len(seg) < 100:
        continue
    ymed = np.median(seg[:,1])
    zmin_l = seg[seg[:,1] < ymed-0.5][:,2].min() if (seg[:,1] < ymed-0.5).sum() else None
    zmin_r = seg[seg[:,1] > ymed+0.5][:,2].min() if (seg[:,1] > ymed+0.5).sum() else None
    print(f"  x[{xs:.1f}]: 左zmin={zmin_l if zmin_l is not None else '-':>6}  右zmin={zmin_r if zmin_r is not None else '-':>6}")

# ============ 特征 5: 货物 = 车厢底之上 ============
print(f"\n[特征5] 货物区(车厢底之上)范围:")
# 从特征2看车厢底 z 大约在 -0.3~0.2
cargo = rel[rel[:,2] > 0.3]
print(f"  z>0.3 货物点: {len(cargo):,}  x [{cargo[:,0].min():.1f},{cargo[:,0].max():.1f}]  "
      f"y [{cargo[:,1].min():.1f},{cargo[:,1].max():.1f}]  z [{cargo[:,2].min():.2f},{cargo[:,2].max():.2f}]")

# 保存特征摘要
feat = {
    "truck_bbox": [rel[:,0].min(), rel[:,0].max(), rel[:,1].min(), rel[:,1].max()],
    "L_m": round(L,1), "W_m": round(W,1), "ratio": round(L/max(W,0.1),1),
    "cab_bbox": [cab[:,0].min(), cab[:,0].max(), cab[:,1].min(), cab[:,1].max()],
    "body_bbox": [body[:,0].min(), body[:,0].max(), body[:,1].min(), body[:,1].max()],
    "z_ground_ref": None,
}
with open(rf"{OUT}\truck_features.json", "w", encoding="utf-8") as f:
    json.dump(feat, f, ensure_ascii=False, indent=2)
print(f"\n特征摘要 -> {OUT}\\truck_features.json")
