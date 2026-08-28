# -*- coding: utf-8 -*-
"""cut_gangjin_final9.py — 钢筋货车最终切割 (v9: 包含车头).
车头 @(6.5,-0.5) x[5.3,7.8]. 货车整体: x[5,27] y[-2,7].
货物: x[13.4,25.1] y[0.5,6.0] z 0.5-1.8 (v7/v8 已验证).
"""
import numpy as np
import laspy
import json, os

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
comb = (np.floor(pts/0.05).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]; ds_rgb = rgb[idx]
hist, edges = np.histogram(ds[:,2], bins=60)
z_ground = (edges[np.argmax(hist)]+edges[np.argmax(hist)+1])/2
print(f"地面={z_ground:.2f}")

# ===== 货车整体范围: x[5,27] y[-2,7] (含车头) =====
truck_zone = (ds[:,0]>4.5)&(ds[:,0]<27)&(ds[:,1]>-2.5)&(ds[:,1]<7.5)
truck = ds[truck_zone]
truck_rgb = ds_rgb[truck_zone]
keep = (truck[:,2] > z_ground+0.05) & (truck[:,2] < z_ground+4)
truck = truck[keep]; truck_rgb = truck_rgb[keep]
print(f"货车整体: {len(truck):,} pts")

# ===== 车头: 红色高结构 (z > 地面+1.5) =====
head = truck[(truck_rgb[:,0]>0.45)&(truck_rgb[:,0]>truck_rgb[:,1]*1.5)&(truck_rgb[:,0]>truck_rgb[:,2]*1.5)]
print(f"[车头红点] {len(head):,}  x[{head[:,0].min():.1f},{head[:,0].max():.1f}]")

# ===== 货物: x[13.4,25.1] y[0.5,6.0] z 0.5-1.8 =====
cargo_mask = ((truck[:,0]>13.3)&(truck[:,0]<25.3)&(truck[:,1]>0.4)&(truck[:,1]<6.1)
              & (truck[:,2]>z_ground+0.5)&(truck[:,2]<z_ground+1.8))
cargo = truck[cargo_mask]
cargo_rgb = truck_rgb[cargo_mask]
cargo_red = (cargo_rgb[:,0]>0.45)&(cargo_rgb[:,0]>cargo_rgb[:,1]*1.5)&(cargo_rgb[:,0]>cargo_rgb[:,2]*1.5)
cargo = cargo[~cargo_red]
print(f"[货物] {len(cargo):,}")
cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
       cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
if cb:
    print(f"  尺寸: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m")

# ===== 车身: 货车整体 - 货物区 - 车头红点 =====
body_mask = ((truck[:,2] > z_ground+0.2) & (truck[:,2] < z_ground+2.5))
body = truck[body_mask]
body_rgb = truck_rgb[body_mask]
# 剔除货物
if cb:
    excl = ((body[:,0]>cb[0]-0.3)&(body[:,0]<cb[1]+0.3)&(body[:,1]>cb[2]-0.3)&(body[:,1]<cb[3]+0.3)
            & (body[:,2]>z_ground+0.5))
    body = body[~excl]; body_rgb = body_rgb[~excl]
# 剔除车头红点
body_red = (body_rgb[:,0]>0.45)&(body_rgb[:,0]>body_rgb[:,1]*1.5)&(body_rgb[:,0]>body_rgb[:,2]*1.5)
body = body[~body_red]
print(f"[车身] {len(body):,}")

# 保存
data = {
    "meta": {"scene": "钢筋-货车(含车头)", "z_ground": round(z_ground,2),
             "truck_zone": [4.5,27,-2.5,7.5],
             "note": "红=车头 蓝=车身 绿=货物(工字钢)"},
    "head": head.tolist(), "body": body.tolist(), "cargo": cargo.tolist(),
    "cargo_bbox": [round(x,2) for x in cb] if cb else None,
}
jpath = os.path.join(OUT, "gangjin_final9.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")

# 查看器
for k in ['head','body','cargo']:
    arr = np.array(data[k])
    if len(arr) > 12000:
        rng = np.random.RandomState(29)
        i2 = rng.choice(len(arr), 12000, replace=False)
        data[k] = arr[i2].tolist()
data_json = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
tpl = r'C:\code\coding-test\measure_demo\output\viewer_target_truck_refined.html'
with open(tpl, 'r', encoding='utf-8') as f:
    html = f.read()
start = html.find('const DATA=')
end = html.find(';\nconst canvas', start)
html = html[:start] + 'const DATA=' + data_json + ';\nconst canvas' + html[end+len(';\nconst canvas'):]
html = html.replace('<title>目标货车 精修版(剔挡板)</title>', '<title>钢筋货车-含车头</title>')
html = html.replace('<h2>🚛 目标货车(剔挡板后)</h2>', '<h2>🏗 钢筋货车(含车头)</h2>')
html = html.replace('· 纯货物', '· 工字钢')
outp = r'C:\code\coding-test\measure_demo\output\viewer_gangjin_final9.html'
with open(outp, 'w', encoding='utf-8') as f:
    f.write(html)
print(f"查看器 -> {outp} ({os.path.getsize(outp)/1024/1024:.2f} MB)")

import re, subprocess, tempfile
m = re.search(r'<script>(.*?)</script>', html, re.DOTALL)
with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False, encoding='utf-8') as tf:
    tf.write(m.group(1))
    j2 = tf.name
r = subprocess.run(['node','--check',j2], capture_output=True, text=True, timeout=20)
print("JS:", "OK" if r.returncode==0 else r.stderr[:300])
os.unlink(j2)
