# -*- coding: utf-8 -*-
"""find_trucks_geometric.py — 纯几何找货车 (不依赖颜色).
核心思想: 货车独有的几何特征是"车厢底悬空":
  - 车厢底: 离地 0.5-1.5m 的长窄水平平面
  - 车厢底下方: 悬空(除轮子外无实心), 而货堆是实心到地面
对比验证: 载货车场景 vs 钢筋场景"""
import numpy as np
import laspy
import json

def analyze_scene(path, name):
    print(f"\n{'='*50}\n=== {name} ===")
    las = laspy.read(path)
    pts = np.column_stack([las.x, las.y, las.z])
    comb = (np.floor(pts / 0.05).astype(np.int64) * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    ds = pts[idx]
    print(f"下采样: {len(ds):,} pts")

    # 地面
    hist, edges = np.histogram(ds[:, 2], bins=60)
    z_ground = (edges[np.argmax(hist)] + edges[np.argmax(hist)+1])/2
    print(f"地面 z = {z_ground:.2f}")

    # 车厢底带: 离地 0.4-2m
    floor_band = ds[(ds[:,2] > z_ground + 0.4) & (ds[:,2] < z_ground + 2.0)]
    if len(floor_band) < 200:
        print("无车厢底带点")
        return
    # z 次峰
    hist2, edges2 = np.histogram(floor_band[:,2], bins=30)
    pk = int(np.argmax(hist2))
    z_floor = (edges2[pk] + edges2[pk+1])/2
    print(f"车厢底次峰 z = {z_floor:.2f} (离地 {z_floor-z_ground:.2f})")

    # 车厢底带内聚类
    from sklearn.cluster import DBSCAN
    band = 0.35
    band_pts = ds[(ds[:,2] > z_floor-band) & (ds[:,2] < z_floor+band)]
    labels = DBSCAN(eps=0.3, min_samples=15, n_jobs=-1).fit_predict(band_pts[:, :2])
    print(f"车厢底带细聚类: {labels.max()+1} 个")

    # 对每个聚类, 检查"车厢底悬空"特征
    for lb in range(labels.max()+1):
        m = labels == lb
        c = band_pts[m]
        if len(c) < 150:
            continue
        Lx = c[:,0].max()-c[:,0].min()
        Ly = c[:,1].max()-c[:,1].min()
        L, W = max(Lx,Ly), min(Lx,Ly)
        ratio = L/max(W,0.1)
        if not (6 < L < 25 and 1.2 < W < 4.5):
            continue
        cx, cy = c[:,0].mean(), c[:,1].mean()
        # 检查车厢底下方是否"悬空" (z_ground+0.1 到 z_floor-0.2 之间的点 = 下方支撑/轮子)
        m_margin = 0.5
        below = ds[(np.abs(ds[:,0]-cx) < L/2) & (np.abs(ds[:,1]-cy) < W/2)
                   & (ds[:,2] > z_ground+0.05) & (ds[:,2] < z_floor-0.15)]
        # 上方货物
        above = ds[(np.abs(ds[:,0]-cx) < L/2) & (np.abs(ds[:,1]-cy) < W/2)
                   & (ds[:,2] > z_floor+0.2) & (ds[:,2] < z_floor+4)]
        # 悬空度: 车厢底投影面积内, 下方支撑点 vs 上方货物点
        print(f"  [{lb}] {L:.1f}x{W:.1f} @({cx:.1f},{cy:.1f}) "
              f"下支撑{len(below):,} 上货物{len(above):,} 上/下={len(above)/max(len(below),1):.1f}")

# 载货车场景
analyze_scene(r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las", "载货车")
# 钢筋场景
analyze_scene(r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las", "钢筋")
