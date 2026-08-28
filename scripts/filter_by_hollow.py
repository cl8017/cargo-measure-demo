# -*- coding: utf-8 -*-
"""filter_by_hollow.py — 用"车厢底下方空心度"筛选真货车.
核心: 货车车厢底下方是悬空的(只有轮子), 货堆顶下方是实心的.
判别: 车厢底投影区域下方(离地0.1 ~ 车厢底-0.3)的点数 vs 上方货物点数.
  货车: 下方点少(仅轮子), 上方点多(货物)
  货堆: 下方点极多(实心堆体)
"""
import json
import numpy as np
import laspy

def load_scene(path):
    las = laspy.read(path)
    pts = np.column_stack([las.x, las.y, las.z])
    comb = (np.floor(pts/0.05).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return pts[idx]

def filter_trucks(path, result_path, out_name):
    ds = load_scene(path)
    with open(result_path, 'r', encoding='utf-8') as f:
        r = json.load(f)
    z_ground = r['z_ground']

    print(f"\n=== {out_name}: 筛选真货车 (下方空心度) ===")
    real = []
    for t in r['trucks']:
        bbox = t['cargo_bbox']
        if not bbox:
            continue
        cx, cy = t['center']
        L, W = t['length_m'], t['width_m']
        z_floor = t['z_floor']
        # 下方: 车厢底投影内, 离地0.1 ~ 车厢底-0.3
        below = ds[(np.abs(ds[:,0]-cx)<L/2) & (np.abs(ds[:,1]-cy)<W/2)
                   & (ds[:,2] > z_ground+0.05) & (ds[:,2] < z_floor-0.25)]
        # 上方货物
        above = np.array(t['cargo_pts'])
        hollow_ratio = len(below) / max(len(above), 1)
        # 货车: 下方少(空心), 上方多
        is_truck = len(above) > 3000 and hollow_ratio < 0.5
        status = "✅货车" if is_truck else "❌货堆"
        print(f"  {t['id']}: 下{len(below):>6,} 上{len(above):>6,} 下/上={hollow_ratio:.2f} {status}")
        if is_truck:
            real.append(t)
    print(f"最终确认货车: {len(real)} 辆")
    return real

# 载货车
filter_trucks(r'C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las',
              r'C:\code\coding-test\measure_demo\output\v6_载货车_colorized.json', "载货车")
# 钢筋
filter_trucks(r'C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las',
              r'C:\code\coding-test\measure_demo\output\v6_钢筋_colorized.json', "钢筋")
