# -*- coding: utf-8 -*-
"""cut_gangjin_final6.py — 钢筋货车最终切割 (精确货物范围).
基于用户反馈: 货物前端车厢凹陷被误标. 精确定义货物:
  x[12.5, 25.5] y[0.5, 6.0] z[地面+0.5, 地面+1.8]  (高密度平台)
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

# ===== 货物: 精确范围 (剔除前端凹陷 x12-12.5) =====
cx0, cx1, cy0, cy1 = 12.5, 25.5, 0.5, 6.0
cz_lo, cz_hi = z_ground + 0.5, z_ground + 1.8
cargo_mask = ((ds[:,0]>cx0)&(ds[:,0]<cx1)&(ds[:,1]>cy0)&(ds[:,1]<cy1)
              & (ds[:,2]>cz_lo)&(ds[:,2]<cz_hi))
cargo = ds[cargo_mask]
cargo_rgb = ds_rgb[cargo_mask]
cargo_red = (cargo_rgb[:,0]>0.45)&(cargo_rgb[:,0]>cargo_rgb[:,1]*1.5)&(cargo_rgb[:,0]>cargo_rgb[:,2]*1.5)
cargo = cargo[~cargo_red]
print(f"[货物] {len(cargo):,} pts")
cb = ([cargo[:,0].min(), cargo[:,0].max(), cargo[:,1].min(), cargo[:,1].max(),
       cargo[:,2].min(), cargo[:,2].max()] if len(cargo) else None)
if cb:
    print(f"  尺寸: {cb[1]-cb[0]:.1f}x{cb[3]-cb[2]:.1f}x{cb[5]-cb[4]:.2f}m")

# ===== 车身: 车厢全部 (x 9-26, y -1.5~6.5), 剔除货物区 =====
body_mask = ((ds[:,0]>9)&(ds[:,0]<26)&(ds[:,1]>-1.5)&(ds[:,1]<6.5)
             & (ds[:,2]>z_ground+0.3)&(ds[:,2]<z_ground+2.5))
body = ds[body_mask]
body_rgb = ds_rgb[body_mask]
body_red = (body_rgb[:,0]>0.45)&(body_rgb[:,0]>body_rgb[:,1]*1.5)&(body_rgb[:,0]>body_rgb[:,2]*1.5)
body = body[~body_red]
# 剔除货物区
if cb:
    excl = ((body[:,0]>cb[0])&(body[:,0]<cb[1])&(body[:,1]>cb[2])&(body[:,1]<cb[3])
            & (body[:,2]>cz_lo)&(body[:,2]<cz_hi))
    body = body[~excl]
print(f"[车身] {len(body):,} pts")

# ===== 红车厢轮廓 =====
head = ds[((ds_rgb[:,0]>0.45)&(ds_rgb[:,0]>ds_rgb[:,1]*1.5)&(ds_rgb[:,0]>ds_rgb[:,2]*1.5))
          & (ds[:,0]>9)&(ds[:,0]<26)&(ds[:,1]>-1.5)&(ds[:,1]<6.5)]
print(f"[红轮廓] {len(head):,} pts")

# 保存
data = {
    "meta": {"scene": "钢筋-货车(最终精确)", "z_ground": round(z_ground,2),
             "cargo_zone": [cx0,cx1,cy0,cy1,cz_lo-z_ground,cz_hi-z_ground],
             "note": "红=车厢轮廓 蓝=车身 绿=货物(工字钢)"},
    "head": head.tolist(), "body": body.tolist(), "cargo": cargo.tolist(),
    "cargo_bbox": [round(x,2) for x in cb] if cb else None,
}
jpath = os.path.join(OUT, "gangjin_final6.json")
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"保存 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")

# 查看器
for k in ['head','body','cargo']:
    arr = np.array(data[k])
    if len(arr) > 12000:
        rng = np.random.RandomState(19)
        i2 = rng.choice(len(arr), 12000, replace=False)
        data[k] = arr[i2].tolist()
data_json = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
tpl = r'C:\code\coding-test\measure_demo\output\viewer_target_truck_refined.html'
with open(tpl, 'r', encoding='utf-8') as f:
    html = f.read()
start = html.find('const DATA=')
end = html.find(';\nconst canvas', start)
html = html[:start] + 'const DATA=' + data_json + ';\nconst canvas' + html[end+len(';\nconst canvas'):]
html = html.replace('<title>目标货车 精修版(剔挡板)</title>', '<title>钢筋货车-最终</title>')
html = html.replace('<h2>🚛 目标货车(剔挡板后)</h2>', '<h2>🏗 钢筋货车(工字钢)</h2>')
html = html.replace('· 纯货物', '· 工字钢')
outp = r'C:\code\coding-test\measure_demo\output\viewer_gangjin_final6.html'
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
