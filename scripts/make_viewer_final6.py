# -*- coding: utf-8 -*-
"""make_viewer_final6.py — 生成 6 件最终查看器."""
import numpy as np
import laspy
import json, os, re, subprocess, tempfile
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
z_floor = -0.0155*cargo[:,0] - 0.680
cargo = cargo[cargo[:,2] >= z_floor]
z_split = -0.012*cargo[:,0] - 0.423
low = cargo[cargo[:,2] < z_split]
up = cargo[cargo[:,2] >= z_split]

def downsample(layer, step=0.02):
    comb = (np.floor(layer/step).astype(np.int64)*np.array([1000000000,1000000,1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    return layer[idx]

# 上层聚类
up2 = downsample(up)
up_lab = DBSCAN(eps=0.08, min_samples=15, n_jobs=-1).fit_predict(up2)
up_cnt = Counter(up_lab[up_lab>=0])
up_main = [cl for cl,n in up_cnt.most_common(3)]
def gather(l2, labels, main_cls):
    centers = {cl: l2[labels==cl][:,1].mean() for cl in main_cls}
    pieces = {cl: [l2[i] for i in range(len(l2)) if labels[i]==cl] for cl in main_cls}
    for i in range(len(l2)):
        if labels[i] not in main_cls:
            best = min(main_cls, key=lambda cl: abs(centers[cl]-l2[i][1]))
            pieces[best].append(l2[i])
    return pieces
up_pieces = gather(up2, up_lab, up_main)

# 下层聚类+大簇切3
low2 = downsample(low)
low_lab = DBSCAN(eps=0.05, min_samples=15, n_jobs=-1).fit_predict(low2)
low_cnt = Counter(low_lab[low_lab>=0])
big_cl = max(low_cnt, key=lambda cl: low_cnt[cl])
big_pts = low2[low_lab==big_cl]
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
big_pieces = [big_pts[(v_big>=va)&(v_big<vb)] for va,vb in [(-10,bounds[0]),(bounds[0],bounds[1]),(bounds[1],10)]]
big_pieces = [p for p in big_pieces if len(p)>100]
other = low2[(low_lab>=0)&(low_lab!=big_cl)]
if len(other):
    v_o = (other[:,:2]-big_pts[:,:2].mean(0))@perp
    centers_p = [(p[:,:2]-big_pts[:,:2].mean(0))@perp for p in big_pieces]
    cents = [c.mean() for c in centers_p]
    for i in range(len(other)):
        best = min(range(len(big_pieces)), key=lambda k: abs(cents[k]-v_o[i]))
        big_pieces[best] = np.vstack([big_pieces[best], other[i]])

# 组装
names = ['下层1','下层2','下层3','上层1','上层2','上层3']
colors = [(255,99,132),(255,159,64),(75,192,192),(153,102,255),(54,162,235),(255,205,86)]
all_p = list(big_pieces) + [np.array(up_pieces[cl]) for cl in up_main]
pieces = []
for i,p in enumerate(all_p):
    rng = np.random.RandomState(i*7+3)
    if len(p) > 7000:
        sel = rng.choice(len(p), 7000, replace=False); p = p[sel]
    pieces.append({"pts": p.tolist(), "color": colors[i], "name": names[i]})
data = {"meta": {"scene": "钢筋-工字钢6件(最终)"}, "pieces": pieces}
data_json = json.dumps(data, ensure_ascii=False, separators=(',', ':'))

html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="UTF-8"><title>工字钢6件(最终)</title>
<style>html,body{{margin:0;padding:0;overflow:hidden;background:#0d1117;font-family:"Microsoft YaHei",sans-serif}}canvas{{display:block}}
#hud{{position:fixed;top:12px;left:12px;z-index:10;background:rgba(13,17,23,.92);border:1px solid #30363d;border-radius:10px;padding:12px 16px;color:#e6edf3;font-size:13px;line-height:1.8}}
#hud h2{{margin:0 0 8px;font-size:15px;color:#58a6ff}}
.pitem{{display:flex;align-items:center;gap:8px;margin:2px 0}}
.sw{{width:14px;height:14px;border-radius:3px}}
#ctl{{position:fixed;bottom:12px;left:50%;transform:translateX(-50%);z-index:10;background:rgba(13,17,23,.9);border:1px solid #30363d;border-radius:8px;padding:6px 14px;color:#8b949e;font-size:12px}}</style></head><body>
<canvas id="cv"></canvas>
<div id="hud"><h2>🏗 工字钢 6件 (最终)</h2><div id="list"></div>
<div style="color:#8b949e;font-size:11px;margin-top:6px">左键旋转 · 滚轮缩放 · 右键平移</div></div>
<div id="ctl">💡 6件: 下1-3 红橙青, 上1-3 紫蓝黄</div>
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
outp = os.path.join(OUT, "viewer_gangjin_final6.html")
with open(outp, 'w', encoding='utf-8') as f:
    f.write(html)
print(f"输出 -> {outp} ({os.path.getsize(outp)/1024/1024:.2f} MB)")

m = re.search(r'<script>(.*?)</script>', html, re.DOTALL)
with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False, encoding='utf-8') as tf:
    tf.write(m.group(1)); j2 = tf.name
r = subprocess.run(['node','--check',j2], capture_output=True, text=True, timeout=20)
print("JS:", "OK" if r.returncode==0 else r.stderr[:300])
os.unlink(j2)
