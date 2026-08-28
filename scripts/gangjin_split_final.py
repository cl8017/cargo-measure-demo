# -*- coding: utf-8 -*-
"""gangjin_split_final.py — 钢筋工字钢最终分割 (6件).
方法:
  1. 剔红 + 底板(z < -0.0155x-0.680)
  2. 斜分界 z=-0.012x-0.423 分上下层
  3. 上层: 3D聚类(eps=0.08) → 3件
  4. 下层: 3D聚类(eps=0.05) 大簇 + 按v峰谷切3件 → 3件
  5. 每件 OBB 测长宽高
"""
import numpy as np
import laspy
import json, os
from collections import Counter
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import DBSCAN

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

mz = (pts[:,0]>13.2)&(pts[:,0]<25.4)&(pts[:,1]>0.35)&(pts[:,1]<6.15)&(pts[:,2]>-1.0)&(pts[:,2]<-0.15)
cargo = pts[mz]; cargo_rgb = rgb[mz]
red = (cargo_rgb[:,0]>0.45)&(cargo_rgb[:,0]>cargo_rgb[:,1]*1.5)&(cargo_rgb[:,0]>cargo_rgb[:,2]*1.5)
cargo = cargo[~red]
# 剔底板
z_floor = -0.0155*cargo[:,0] - 0.680
cargo = cargo[cargo[:,2] >= z_floor]
# 斜分层
z_split = -0.012*cargo[:,0] - 0.423
low = cargo[cargo[:,2] < z_split]
up = cargo[cargo[:,2] >= z_split]
print(f"下层: {len(low):,}  上层: {len(up):,}")

def downsample(layer, step=0.02):
    comb = (np.floor(layer/step).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return layer[idx]

# ===== 上层 3D 聚类 =====
up2 = downsample(up)
up_lab = DBSCAN(eps=0.08, min_samples=15, n_jobs=-1).fit_predict(up2)
up_cnt = Counter(up_lab[up_lab>=0])
up_main = [cl for cl,n in up_cnt.most_common(3)]
print(f"上层主簇: {[(cl, up_cnt[cl]) for cl in up_main]}")

def gather(l2, labels, main_cls):
    centers = {cl: l2[labels==cl][:,1].mean() for cl in main_cls}
    pieces = {cl: [l2[i] for i in range(len(l2)) if labels[i]==cl] for cl in main_cls}
    for i in range(len(l2)):
        if labels[i] not in main_cls:
            best = min(main_cls, key=lambda cl: abs(centers[cl]-l2[i][1]))
            pieces[best].append(l2[i])
    return pieces

up_pieces = gather(up2, up_lab, up_main)

# ===== 下层 3D 聚类 + 大簇按v切3件 =====
low2 = downsample(low)
low_lab = DBSCAN(eps=0.05, min_samples=15, n_jobs=-1).fit_predict(low2)
low_cnt = Counter(low_lab[low_lab>=0])
big_cl = max(low_cnt, key=lambda cl: low_cnt[cl]) if low_cnt else -1
print(f"下层大簇: {big_cl} ({low_cnt.get(big_cl,0)}点)")

# 主轴 (用大簇)
big_pts = low2[low_lab==big_cl]
xyb = big_pts[:,:2] - big_pts[:,:2].mean(0)
covb = np.cov(xyb.T); evb, vecb = np.linalg.eigh(covb)
main_ax = vecb[:,-1]; perp = np.array([-main_ax[1], main_ax[0]])
v_big = xyb @ perp

# 大簇 v 峰谷
hist, edges = np.histogram(v_big, bins=50)
sm = gaussian_filter1d(hist.astype(float), 2)
peaks = sorted((edges[i]+edges[i+1])/2 for i in range(2, len(sm)-2)
               if sm[i]>=sm[i-1] and sm[i]>=sm[i+1] and sm[i]>300)
bounds = []
for i in range(len(peaks)-1):
    a,b = peaks[i], peaks[i+1]
    if b-a < 0.1: continue
    bv,bh = a,1e9
    for j in range(len(sm)-1):
        mid=(edges[j]+edges[j+1])/2
        if a<mid<b and sm[j]<bh: bh,bv=sm[j],mid
    bounds.append(bv)
print(f"大簇 v 峰: {[round(p,2) for p in peaks]}, 切分谷: {[round(b,2) for b in bounds]}")

# 大簇切 3 件
big_pieces = []
for i,(va,vb) in enumerate([(-10,bounds[0]),(bounds[0],bounds[1]),(bounds[1],10)]):
    seg = big_pts[(v_big>=va)&(v_big<vb)]
    if len(seg) > 100:
        big_pieces.append(seg)
print(f"大簇切成: {[len(p) for p in big_pieces]}件")

# 下层其他簇归并到最近的大簇件
other_mask = (low_lab>=0) & (low_lab!=big_cl)
other_pts = low2[other_mask]
# 归并到 v 最近的大簇件
if len(other_pts):
    v_o = (other_pts[:,:2] - big_pts[:,:2].mean(0)) @ perp
    centers_p = []
    for p in big_pieces:
        pp = p[:,:2] - big_pts[:,:2].mean(0)
        centers_p.append((pp@perp).mean())
    for i in range(len(other_pts)):
        best = min(range(len(big_pieces)), key=lambda k: abs(centers_p[k]-v_o[i]))
        big_pieces[best] = np.vstack([big_pieces[best], other_pts[i]])
print(f"下层最终件数: {len(big_pieces)}, 点数: {[len(p) for p in big_pieces]}")

# ===== 测量 =====
def measure(seg, tag):
    xy = seg[:,:2]; xyc = xy-xy.mean(0)
    cov = np.cov(xyc.T); ev, vec = np.linalg.eigh(cov)
    ax = vec[:,-1]
    lp = xyc@ax; wp = xyc@np.array([-ax[1],ax[0]])
    L,W,H = lp.max()-lp.min(), wp.max()-wp.min(), seg[:,2].max()-seg[:,2].min()
    print(f"{tag}: 长{L:.2f}m 宽{W:.2f}m 高{H:.2f}m  y[{seg[:,1].min():.1f},{seg[:,1].max():.1f}]")
    return {"name": tag, "L": round(L,2), "W": round(W,2), "H": round(H,2),
            "pts": seg, "y_center": round(seg[:,1].mean(),2)}

print("\n===== 6 件尺寸 =====")
results = []
for i,p in enumerate(big_pieces):
    results.append(measure(p, f"下层件{i+1}"))
for cl in up_main:
    p = np.array(up_pieces[cl])
    results.append(measure(p, f"上层件{cl}"))

# 保存 JSON
json_out = {"scene": "钢筋-工字钢6件(最终)", "pieces": [
    {"name": r["name"], "L": r["L"], "W": r["W"], "H": r["H"], "y_center": r["y_center"]}
    for r in results]}
with open(os.path.join(OUT, "gangjin_final6.json"), "w", encoding="utf-8") as f:
    json.dump(json_out, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> gangjin_final6.json")
