# -*- coding: utf-8 -*-
"""gangjin_final_deliver.py — 钢筋工字钢 6 件最终交付.
用户确认: 2层×3件, 上下层同规格(长~12m, 宽~1m, 高~0.4m).
关键修正: 
  - 货物无独立底板层, 下层工字钢 z[-1.04,-0.65], 上层 z[-0.65,-0.26] (等高!)
  - 上层: 3D聚类(eps=0.08) 分3件
  - 下层: 3D聚类(eps=0.05)大簇 + v(垂直主轴)峰谷切3件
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

mz = (pts[:,0]>13.2)&(pts[:,0]<25.4)&(pts[:,1]>0.35)&(pts[:,1]<6.15)&(pts[:,2]>-1.6)&(pts[:,2]<-0.15)
cargo = pts[mz]; cargo_rgb = rgb[mz]
red = (cargo_rgb[:,0]>0.45)&(cargo_rgb[:,0]>cargo_rgb[:,1]*1.5)&(cargo_rgb[:,0]>cargo_rgb[:,2]*1.5)
cargo = cargo[~red]

# 分层: 下层 z[-1.04,-0.65], 上层 z[-0.65,-0.26]
low = cargo[(cargo[:,2]>-1.04)&(cargo[:,2]<-0.65)]
up = cargo[(cargo[:,2]>=-0.65)&(cargo[:,2]<-0.26)]
print(f"下层: {len(low):,}  上层: {len(up):,}")

def downsample(layer, step=0.02):
    comb = (np.floor(layer/step).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return layer[idx]

def measure(seg):
    xy=seg[:,:2]; xyc=xy-xy.mean(0)
    cov=np.cov(xyc.T); ev,vec=np.linalg.eigh(cov)
    ax=vec[:,-1]; lp=xyc@ax; wp=xyc@np.array([-ax[1],ax[0]])
    return (round(lp.max()-lp.min(),2), round(wp.max()-wp.min(),2),
            round(seg[:,2].max()-seg[:,2].min(),2), round(seg[:,1].mean(),2))

# ===== 上层 3D 聚类 =====
up2 = downsample(up)
up_lab = DBSCAN(eps=0.08, min_samples=15, n_jobs=-1).fit_predict(up2)
up_cnt = Counter(up_lab[up_lab>=0])
up_main = [cl for cl,n in up_cnt.most_common(3)]
print(f"上层主簇: {[(cl, up_cnt[cl]) for cl in up_main]}")

# ===== 下层: 大簇 + v切3件 =====
low2 = downsample(low)
low_lab = DBSCAN(eps=0.05, min_samples=15, n_jobs=-1).fit_predict(low2)
low_cnt = Counter(low_lab[low_lab>=0])
big_cl = max(low_cnt, key=lambda cl: low_cnt[cl])
big_pts = low2[low_lab==big_cl]
print(f"下层大簇: {len(big_pts):,}点")

# 大簇主轴 + v
xyb = big_pts[:,:2]-big_pts[:,:2].mean(0)
covb = np.cov(xyb.T); evb, vecb = np.linalg.eigh(covb)
main_ax = vecb[:,-1]; perp = np.array([-main_ax[1], main_ax[0]])
v_big = xyb @ perp
hist, edges = np.histogram(v_big, bins=50)
sm = gaussian_filter1d(hist.astype(float), 2)
peaks = sorted((edges[i]+edges[i+1])/2 for i in range(2,len(sm)-2)
               if sm[i]>=sm[i-1] and sm[i]>=sm[i+1] and sm[i]>300)
bounds = []
for i in range(len(peaks)-1):
    a,b=peaks[i],peaks[i+1]
    if b-a<0.1: continue
    bv,bh=a,1e9
    for j in range(len(sm)-1):
        mid=(edges[j]+edges[j+1])/2
        if a<mid<b and sm[j]<bh: bh,bv=sm[j],mid
    bounds.append(bv)
print(f"下层 v峰: {[round(p,2) for p in peaks]}, 谷: {[round(b,2) for b in bounds]}")

low_pieces = []
for va,vb in [(-10,bounds[0]),(bounds[0],bounds[1]),(bounds[1],10)]:
    seg = big_pts[(v_big>=va)&(v_big<vb)]
    if len(seg)>100:
        low_pieces.append(seg)
# 其他簇归并
other = low2[(low_lab>=0)&(low_lab!=big_cl)]
if len(other):
    v_o = (other[:,:2]-big_pts[:,:2].mean(0))@perp
    cents = [(p[:,:2]-big_pts[:,:2].mean(0))@perp for p in low_pieces]
    cents = [cc.mean() for cc in cents]
    for i in range(len(other)):
        best = min(range(len(low_pieces)), key=lambda k: abs(cents[k]-v_o[i]))
        low_pieces[best] = np.vstack([low_pieces[best], other[i]])
print(f"下层件数: {len(low_pieces)}")

# ===== 结果 =====
print("\n===== 6 件尺寸 (最终) =====")
results = []
for i,p in enumerate(low_pieces):
    L,W,H,yc = measure(p)
    print(f"下层件{i+1}: 长{L} 宽{W} 高{H}  y中心{yc}")
    results.append({"layer":"下层","piece":i+1,"L":L,"W":W,"H":H})
for i,cl in enumerate(up_main):
    p = up2[up_lab==cl]
    L,W,H,yc = measure(p)
    print(f"上层件{i+1}: 长{L} 宽{W} 高{H}  y中心{yc}")
    results.append({"layer":"上层","piece":i+1,"L":L,"W":W,"H":H})

with open(os.path.join(OUT,"gangjin_final_deliver.json"),"w",encoding="utf-8") as f:
    json.dump({"scene":"钢筋-工字钢6件(最终)","pieces":results}, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> gangjin_final_deliver.json")
