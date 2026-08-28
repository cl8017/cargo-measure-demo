# -*- coding: utf-8 -*-
"""gangjin_deliver_v2.py — 钢筋工字钢 6 件最终交付 (v2, 下层用上层OBB切).
关键修正: 下层件用上层对应件的完整 OBB(长轴+垂直轴范围)切, 长度=上层.
对应关系(用户确认): 下1↔上2, 下2↔上3, 下3↔上1.
"""
import numpy as np
import laspy
import json, os, re, subprocess, tempfile
from collections import Counter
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
low = cargo[(cargo[:,2]>-1.04)&(cargo[:,2]<-0.65)]
up = cargo[(cargo[:,2]>=-0.65)&(cargo[:,2]<-0.26)]

def downsample(layer, step=0.02):
    comb = (np.floor(layer/step).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return layer[idx]

# 上层聚类 → 3件 + OBB
up2 = downsample(up)
up_lab = DBSCAN(eps=0.08, min_samples=15, n_jobs=-1).fit_predict(up2)
up_cnt = Counter(up_lab[up_lab>=0])
up_main = [cl for cl,n in up_cnt.most_common(3)]
up_obb = []
for cl in up_main:
    p = up2[up_lab==cl]
    xy = p[:,:2]; xyc = xy - xy.mean(0)
    cov = np.cov(xyc.T); ev, vec = np.linalg.eigh(cov)
    ax = vec[:,-1]; vp_vec = np.array([-ax[1], ax[0]])
    lp = xyc @ ax; vp = xyc @ vp_vec
    up_obb.append((cl, p[:,1].mean(), ax, xy.mean(0),
                   lp.min(), lp.max(), vp.min(), vp.max()))
up_obb.sort(key=lambda x: x[1])  # 上1=y最小

# 下层
low2 = downsample(low)
down_map = {1:2, 2:3, 3:1}  # 下N 对应 上M

print("===== 6 件尺寸 (最终交付 v2) =====")
results = []
all_pieces = []
for i,(cl,yc,ax,ctr,lmin,lmax,vmin,vmax) in enumerate(up_obb):
    upN = i+1
    # 上层
    p_up = up2[up_lab==cl]
    xy2 = p_up[:,:2]; xy2c = xy2 - xy2.mean(0)
    cov2 = np.cov(xy2c.T); ev2, vec2 = np.linalg.eigh(cov2)
    ax2 = vec2[:,-1]
    lp2 = xy2c @ ax2; wp2 = xy2c @ np.array([-ax2[1], ax2[0]])
    Lu = round(lp2.max()-lp2.min(),2); Wu = round(wp2.max()-wp2.min(),2)
    Hu = round(p_up[:,2].max()-p_up[:,2].min(),2)
    # 下层 (用上层 OBB 切)
    downN = [k for k,v in down_map.items() if v==upN][0]
    xy_l = low2[:,:2] - ctr
    lp_l = xy_l @ ax; vp_l = xy_l @ np.array([-ax[1], ax[0]])
    mask = (lp_l>=lmin)&(lp_l<=lmax)&(vp_l>=vmin)&(vp_l<=vmax)
    seg = low2[mask]
    xy3 = seg[:,:2]; xy3c = xy3 - xy3.mean(0)
    cov3 = np.cov(xy3c.T); ev3, vec3 = np.linalg.eigh(cov3)
    ax3 = vec3[:,-1]
    lp3 = xy3c @ ax3; wp3 = xy3c @ np.array([-ax3[1], ax3[0]])
    Ld = round(lp3.max()-lp3.min(),2); Wd = round(wp3.max()-wp3.min(),2)
    Hd = round(seg[:,2].max()-seg[:,2].min(),2)
    print(f"下{downN}: {Ld} × {Wd} × {Hd}   (用上{upN}边界)")
    print(f"上{upN}: {Lu} × {Wu} × {Hu}")
    results.append({"name":f"下{downN}","L":Ld,"W":Wd,"H":Hd,"note":f"用上层{upN}OBB切"})
    results.append({"name":f"上{upN}","L":Lu,"W":Wu,"H":Hu,"note":"3D聚类"})
    all_pieces.append((seg, f"下{downN}"))
    all_pieces.append((p_up, f"上{upN}"))

json_out = {"scene":"钢筋-工字钢6件(最终交付v2)",
            "method":"上层3D聚类OBB + 下层用上层OBB切(长度一致)",
            "correspondence":"下1↔上2, 下2↔上3, 下3↔上1",
            "pieces":results}
with open(os.path.join(OUT,"gangjin_final_deliver.json"),"w",encoding="utf-8") as f:
    json.dump(json_out, f, ensure_ascii=False, indent=2)
print(f"\n保存 -> gangjin_final_deliver.json")

# ===== 查看器 =====
names = ['下1','下2','下3','上1','上2','上3']
colors = [(255,99,132),(255,159,64),(75,192,192),(153,102,255),(54,162,235),(255,205,86)]
# 按名称排序 pieces (下1,下2,下3,上1,上2,上3)
name_map = {n: p for p, n in all_pieces}
pieces = []
for i, nm in enumerate(names):
    p = name_map[nm]
    rng = np.random.RandomState(i*7+3)
    if len(p) > 7000:
        sel = rng.choice(len(p), 7000, replace=False); p = p[sel]
    pieces.append({"pts": p.tolist(), "color": colors[i], "name": nm})
data = {"meta": {"scene":"钢筋-工字钢6件(最终交付v2)"}, "pieces": pieces}
data_json = json.dumps(data, ensure_ascii=False, separators=(',', ':'))

html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="UTF-8"><title>工字钢6件(最终v2)</title>
<style>html,body{{margin:0;padding:0;overflow:hidden;background:#0d1117;font-family:"Microsoft YaHei",sans-serif}}canvas{{display:block}}
#hud{{position:fixed;top:12px;left:12px;z-index:10;background:rgba(13,17,23,.92);border:1px solid #30363d;border-radius:10px;padding:12px 16px;color:#e6edf3;font-size:13px;line-height:1.8}}
#hud h2{{margin:0 0 8px;font-size:15px;color:#58a6ff}}
.pitem{{display:flex;align-items:center;gap:8px;margin:2px 0}}
.sw{{width:14px;height:14px;border-radius:3px}}
#ctl{{position:fixed;bottom:12px;left:50%;transform:translateX(-50%);z-index:10;background:rgba(13,17,23,.9);border:1px solid #30363d;border-radius:8px;padding:6px 14px;color:#8b949e;font-size:12px}}</style></head><body>
<canvas id="cv"></canvas>
<div id="hud"><h2>🏗 工字钢 6件 (最终v2)</h2><div id="list"></div>
<div style="color:#8b949e;font-size:11px;margin-top:6px">左键旋转 · 滚轮缩放 · 右键平移</div></div>
<div id="ctl">💡 下层=上层OBB切, 长度一致</div>
<script>
const DATA={data_json};
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
let W=innerWidth,H=innerHeight;cv.width=W;cv.height=H;
addEventListener('resize',()=>{{W=cv.width=innerWidth;H=cv.height=innerHeight}});
let xmin=1e9,xmax=-1e9,ymin=1e9,ymax=-1e9,zmin=1e9,zmax=-1e9;
function scan(p){{if(p[0]<xmin)xmin=p[0];if(p[0]>xmax)xmax=p[0];if(p[1]<ymin)ymin=p[1];if(p[1]>ymax)ymax=p[1];if(p[2]<zmin)zmin=p[2];if(p[2]>zmax)zmax=p[2];}}
for(const t of DATA.pieces)for(const p of t.pts)scan(p);
const center=[(xmin+xmax)/2,(ymin+ymax)/2,(zmin+zmax)/2],span=Math.max(xmax-xmin,ymax-ymin,zmax-zmin,1);
let cam={{dist:span*0.95,theta:-0.8,phi:1.05,tx:center[0],ty:center[1],tz:center[2]}};
let drag=null,lx=0,ly=0;
function camPos(){{return[cam.tx+cam.dist*Math.sin(cam.phi)*Math.sin(cam.theta),cam.ty+cam.dist*Math.cos(cam.phi),cam.tz+cam.dist*Math.sin(cam.phi)*Math.cos(cam.theta)]}}
function cr(a,b){{return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}}
function dt(a,b){{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}}
function pr(p){{
 const[cx,cy,cz]=camPos();const f=[cam.tx-cx,cam.ty-cy,cam.tz-cz],fl=Math.hypot(f[0],f[1],f[2]),fn=[f[0]/fl,f[1]/fl,f[2]/fl];
 const up=[0,1,0],r=cr(fn,up),rl=Math.hypot(r[0],r[1],r[2]),rx=[r[0]/rl,r[1]/rl,r[2]/rl];
 const uy=cr(rx,fn),ul=Math.hypot(uy[0],uy[1],uy[2]),u=[uy[0]/ul,uy[1]/ul,uy[2]/ul];
 const dd=[p[0]-cx,p[1]-cy,p[2]-cz];const xc=dt(dd,rx),yc=dt(dd,u),zc=dt(dd,fn);
 if(zc<=0.01)return null;const s=Math.min(W,H)*0.6;
 return[W/2+xc/zc*s,H/2-yc/zc*s,zc];
}}
function render(){{
 ctx.clearRect(0,0,W,H);ctx.fillStyle='#0d1117';ctx.fillRect(0,0,W,H);
 const proj=[];
 for(const t of DATA.pieces){{for(const p of t.pts){{const q=pr(p);if(q)proj.push([q[0],q[1],q[2],t.color[0],t.color[1],t.color[2],0.9]);}}}}
 proj.sort((a,b)=>b[2]-a[2]);
 for(const p of proj){{ctx.globalAlpha=p[6];ctx.fillStyle=`rgb(${{p[3]|0}},${{p[4]|0}},${{p[5]|0}})`;ctx.fillRect(p[0],p[1],2.5,2.5);}}
 ctx.globalAlpha=1;requestAnimationFrame(render);
}}
cv.onmousedown=e=>{{drag=e.button;lx=e.clientX;ly=e.clientY}};
addEventListener('mousemove',e=>{{if(drag===null)return;const dx=e.clientX-lx,dy=e.clientY-ly;lx=e.clientX;ly=e.clientY;
 if(drag===0){{cam.theta-=dx*0.008;cam.phi-=dy*0.008;cam.phi=Math.max(0.15,Math.min(Math.PI-0.15,cam.phi));}}
 else if(drag===2){{cam.tx+=dx*0.06*cam.dist/span;cam.ty-=dy*0.06*cam.dist/span;}}}});
addEventListener('mouseup',()=>drag=null);
cv.onwheel=e=>{{e.preventDefault();cam.dist*=e.deltaY>0?1.1:0.9;}};
document.oncontextmenu=e=>e.preventDefault();
const list=document.getElementById('list');
for(const t of DATA.pieces){{const dd=document.createElement('div');dd.className='pitem';
 dd.innerHTML='<span class="sw" style="background:rgb('+t.color+')"></span><b>'+t.name+'</b> '+t.pts.length+'点';list.appendChild(dd);}}
requestAnimationFrame(render);
</script></body></html>"""
outp = os.path.join(OUT, "viewer_gangjin_final.html")
with open(outp, 'w', encoding='utf-8') as f:
    f.write(html)
print(f"输出 -> {outp} ({os.path.getsize(outp)/1024/1024:.2f} MB)")

m = re.search(r'<script>(.*?)</script>', html, re.DOTALL)
with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False, encoding='utf-8') as tf:
    tf.write(m.group(1)); j2 = tf.name
r = subprocess.run(['node','--check',j2], capture_output=True, text=True, timeout=20)
print("JS:", "OK" if r.returncode==0 else r.stderr[:300])
os.unlink(j2)
