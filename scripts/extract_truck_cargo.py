# -*- coding: utf-8 -*-
"""extract_truck_cargo.py — 以红色车头(18,0)为锚点, 提取整辆货车(车头+车厢+货物).
用户确认: 红色车头在 (18,0) 附近, 车厢在车头后方, 车上有2排x10个吨袋."""
import numpy as np
import laspy
import os, json

LAS_IN = r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las"
OUT = r"C:\code\coding-test\measure_demo\output"

las = laspy.read(LAS_IN)
pts = np.column_stack([las.x, las.y, las.z])
rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0

# 车头中心 (红点密集处)
HX, HY = 18.2, -0.3
print(f"车头锚点: ({HX}, {HY})")

# 找车厢方向: 从车头往某个方向看货物。先看车头周围 15m 内所有点分布
# 车一般沿 x 或 y 停。检查车头前方(x>20 或 y<-2)哪边有货物
sel = (pts[:, 2] > 0.3) & (pts[:, 2] < 3.5)
sub = pts[sel]
sub_rgb = rgb[sel]

# 车头相对锚点的距离
dx = sub[:, 0] - HX
dy = sub[:, 1] - HY
dist = np.hypot(dx, dy)
# 在 1-15m 内的点
near = dist < 15
npts = sub[near]
nrgb = sub_rgb[near]
ndx, ndy = dx[near], dy[near]

# 看哪一侧密度高 (车头后方是车厢+货)
print("\n车头周围 1-15m 点分布 (按象限):")
quad = {
    "+x+y": ((ndx > 1) & (ndy > 1)).sum(),
    "+x-y": ((ndx > 1) & (ndy < -1)).sum(),
    "-x+y": ((ndx < -1) & (ndy > 1)).sum(),
    "-x-y": ((ndx < -1) & (ndy < -1)).sum(),
    "+x": (ndx > 1).sum(),
    "-x": (ndx < -1).sum(),
    "+y": (ndy > 1).sum(),
    "-y": (ndy < -1).sum(),
}
for k, v in quad.items():
    print(f"  {k}: {v:,}")

# 车辆朝向: 沿最密集方向
print("\n沿 x 方向每 2m 点数 (y 任意):")
for xb in range(int(HX-12), int(HX+13), 2):
    cnt = ((npts[:, 0] > xb) & (npts[:, 0] < xb+2)).sum()
    print(f"  x {xb}-{xb+2}: {cnt:>6,}")

print("\n沿 y 方向每 2m 点数 (x 任意):")
for yb in range(int(HY-10), int(HY+11), 2):
    cnt = ((npts[:, 1] > yb) & (npts[:, 1] < yb+2)).sum()
    print(f"  y {yb}-{yb+2}: {cnt:>6,}")
