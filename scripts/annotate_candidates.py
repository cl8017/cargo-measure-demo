# -*- coding: utf-8 -*-
"""annotate_candidates.py — 在钢筋场景 3D 查看器中标注候选货车位置.
用户: 在 3D 里看哪个候选是真货车, 告诉我坐标. 用于约束切割. """
import numpy as np
import laspy
import os
import json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

# 候选 (下方空心 + 上方有货)
cands = [
    (1, 24.6, 21.0, 14.0, 4.0),
    (2, 30.9, -2.0, 9.5, 4.0),
    (3, 10.2, 20.5, 8.0, 3.0),
    (4, 16.0, -26.3, 15.5, 4.0),
    (5, 20.0, -25.2, 8.5, 2.0),
    (6, -2.5, -36.5, 8.5, 2.5),
]

# 读点云 (10cm 下采样 + 抽稀)
las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
comb = (np.floor(pts/0.1).astype(np.int64)*np.array([10000000,10000,1])).sum(1)
_, idx = np.unique(comb, return_index=True)
ds = pts[idx]; ds_rgb = rgb[idx]
if len(ds) > 120000:
    rng = np.random.RandomState(7)
    sel = rng.choice(len(ds), 120000, replace=False)
    ds = ds[sel]; ds_rgb = ds_rgb[sel]

data = {"scene": "钢筋场景-候选货车标注", "pts": ds.tolist(), "rgb": ds_rgb.tolist(),
        "cands": [{"id": c[0], "x": c[1], "y": c[2], "L": c[3], "W": c[4]} for c in cands]}
data_json = json.dumps(data, ensure_ascii=False, separators=(',', ':'))

html = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>钢筋候选标注</title>
<style>
  html,body{margin:0;padding:0;overflow:hidden;background:#0d1117;font-family:"Microsoft YaHei","PingFang SC",sans-serif}
  #app{position:fixed;inset:0}canvas{display:block}
  #hud{position:fixed;top:12px;left:12px;z-index:10;background:rgba(13,17,23,.92);border:1px solid #30363d;border-radius:10px;padding:12px 16px;color:#e6edf3;font-size:13px;line-height:1.7;max-width:300px;box-shadow:0 4px 20px rgba(0,0,0,.4)}
  #hud h2{margin:0 0 6px;font-size:15px;color:#58a6ff}
  #controls{position:fixed;bottom:12px;left:50%;transform:translateX(-50%);z-index:10;background:rgba(13,17,23,.9);border:1px solid #30363d;border-radius:8px;padding:6px 12px;color:#8b949e;font-size:12px;display:flex;gap:14px;align-items:center}
  button{background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:3px 10px;cursor:pointer;font-size:12px}
  button:hover{background:#30363d}
  #loading{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;background:#0d1117;color:#58a6ff;font-size:16px;z-index:100}
</style>
</head>
<body>
<div id="loading">正在加载…</div>
<canvas id="app"></canvas>
<div id="hud"><h2>🏗 钢筋场景-候选货车</h2>
  <div id="list"></div>
  <div style="color:#8b949e;margin-top:6px;font-size:12px">旋转查找, 哪个是拉钢筋的货车? 告诉我编号</div>
</div>
<div id="controls">
  <span>🖱 左键旋转 · 滚轮缩放 · 右键平移</span>
  <button id="btnReset">重置</button>
  <button id="btnAuto">自动旋转</button>
</div>
<script>
const DATA=__DATA__;
const canvas=document.getElementById('app'),ctx=canvas.getContext('2d');
let W=innerWidth,H=innerHeight;canvas.width=W;canvas.height=H;
addEventListener('resize',()=>{W=canvas.width=innerWidth;H=canvas.height=innerHeight});
let xmin=1e9,xmax=-1e9,ymin=1e9,ymax=-1e9,zmin=1e9,zmax=-1e9;
for(const p of DATA.pts){if(p[0]<xmin)xmin=p[0];if(p[0]>xmax)xmax=p[0];if(p[1]<ymin)ymin=p[1];if(p[1]>ymax)ymax=p[1];if(p[2]<zmin)zmin=p[2];if(p[2]>zmax)zmax=p[2];}
const center=[(xmin+xmax)/2,(ymin+ymax)/2,(zmin+zmax)/2],span=Math.max(xmax-xmin,ymax-ymin,zmax-zmin,1);
let cam={dist:span*0.9,theta:-0.7,phi:1.05,tx:center[0],ty:center[1],tz:center[2]};
let autoRotate=false,dragging=null,lastX=0,lastY=0;
function camPos(){return[cam.tx+cam.dist*Math.sin(cam.phi)*Math.sin(cam.theta),cam.ty+cam.dist*Math.cos(cam.phi),cam.tz+cam.dist*Math.sin(cam.phi)*Math.cos(cam.theta)]}
function cross(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}
function project(p){
  const[cx,cy,cz]=camPos();
  const f=[cam.tx-cx,cam.ty-cy,cam.tz-cz],fl=Math.hypot(f[0],f[1],f[2]),fn=f.map(v=>v/fl);
  const up=[0,1,0],r=cross(fn,up),rl=Math.hypot(r[0],r[1],r[2]),rx=r.map(v=>v/rl);
  const uy=cross(rx,fn),ul=Math.hypot(uy[0],uy[1],uy[2]),u=uy.map(v=>v/ul);
  const d=[p[0]-cx,p[1]-cy,p[2]-cz];
  const xc=dot(d,rx),yc=dot(d,u),zc=dot(d,fn);
  if(zc<=0.01)return null;
  const s=Math.min(W,H)*0.6;
  return[W/2+xc/zc*s,H/2-yc/zc*s,zc];
}
const COLORS=[[255,215,0],[255,99,132],[54,162,235],[75,192,192],[153,102,255],[255,159,64]];
function render(){
  ctx.clearRect(0,0,W,H);
  const g=ctx.createLinearGradient(0,0,0,H);g.addColorStop(0,'#0d1117');g.addColorStop(1,'#161b22');
  ctx.fillStyle=g;ctx.fillRect(0,0,W,H);
  if(autoRotate)cam.theta+=0.004;
  const proj=[];
  for(let i=0;i<DATA.pts.length;i++){
    const pr=project(DATA.pts[i]);if(!pr)continue;
    proj.push([pr[0],pr[1],pr[2],DATA.rgb[i][0]*255,DATA.rgb[i][1]*255,DATA.rgb[i][2]*255,0.7]);
  }
  // 候选标注 (红色球 + 编号)
  const marks=[];
  for(const c of DATA.cands){
    const pr=project([c.x,c.y,0]);if(!pr)continue;
    const col=COLORS[(c.id-1)%COLORS.length];
    marks.push([pr[0],pr[1],pr[2],col[0],col[1],col[2],1,c.id]);
    const pr2=project([c.x,c.y,2]);if(pr2)marks.push([pr2[0],pr2[1],pr2[2],col[0],col[1],col[2],1,c.id]);
  }
  proj.sort((a,b)=>b[2]-a[2]);
  for(const p of proj){
    ctx.globalAlpha=p[6];
    ctx.fillStyle=`rgb(${p[3]|0},${p[4]|0},${p[5]|0})`;
    ctx.fillRect(p[0],p[1],2,2);
  }
  ctx.globalAlpha=1;
  for(const m of marks){
    ctx.fillStyle=`rgb(${m[3]},${m[4]},${m[5]})`;
    ctx.beginPath();ctx.arc(m[0],m[1],7,0,Math.PI*2);ctx.fill();
    ctx.fillStyle='#fff';ctx.font='bold 14px sans-serif';
    ctx.textAlign='center';ctx.fillText(m[7],m[0],m[1]+5);
  }
  requestAnimationFrame(render);
}
canvas.onmousedown=e=>{dragging=e.button;lastX=e.clientX;lastY=e.clientY};
addEventListener('mousemove',e=>{
  if(dragging===null)return;
  const dx=e.clientX-lastX,dy=e.clientY-lastY;lastX=e.clientX;lastY=e.clientY;
  if(dragging===0){cam.theta-=dx*0.008;cam.phi-=dy*0.008;cam.phi=Math.max(0.15,Math.min(Math.PI-0.15,cam.phi));}
  else if(dragging===2){cam.tx+=dx*0.06*cam.dist/span;cam.ty-=dy*0.06*cam.dist/span;}
});
addEventListener('mouseup',()=>dragging=null);
canvas.onwheel=e=>{e.preventDefault();cam.dist*=e.deltaY>0?1.1:0.9;cam.dist=Math.max(span*0.05,Math.min(span*5,cam.dist));};
document.oncontextmenu=e=>e.preventDefault();
btnReset.onclick=()=>{cam={dist:span*0.9,theta:-0.7,phi:1.05,tx:center[0],ty:center[1],tz:center[2]};};
btnAuto.onclick=()=>autoRotate=!autoRotate;
const list=document.getElementById('list');
DATA.cands.forEach(c=>{
  const d=document.createElement('div');
  d.style.margin='3px 0';
  const col=COLORS[(c.id-1)%COLORS.length];
  d.innerHTML='<span style="display:inline-block;width:12px;height:12px;background:rgb('+col+');border-radius:2px;margin-right:6px"></span>'
    +'<b>候选'+c.id+'</b>: ('+c.x+', '+c.y+') '+c.L+'×'+c.W+'m';
  list.appendChild(d);
});
document.getElementById('loading').style.display='none';
requestAnimationFrame(render);
</script>
</body>
</html>
"""
html = html.replace('__DATA__', data_json)
outp = os.path.join(OUT, "viewer_gangjin_candidates.html")
with open(outp, 'w', encoding='utf-8') as f:
    f.write(html)
print(f"输出 -> {outp} ({os.path.getsize(outp)/1024/1024:.2f} MB)")
