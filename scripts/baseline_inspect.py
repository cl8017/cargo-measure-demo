"""应急验证:直接读载货车 las,看数据结构 + 基础统计"""
import time, sys
import laspy
import numpy as np

las_path = r'C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_uncolorized.las'

t0 = time.time()
las = laspy.read(las_path)
print(f'load: {time.time()-t0:.1f}s')

# 看看字段
print('\n--- point format & dims ---')
print('format:', las.point_format.id)
print('dims:', list(las.point_format.dimension_names))
print('n_points:', len(las.x))

# XYZ 范围
print(f'\nxyz stats:')
print(f'  x: {las.x.min():.2f} ~ {las.x.max():.2f}  span {las.x.max()-las.x.min():.2f}')
print(f'  y: {las.y.min():.2f} ~ {las.y.max():.2f}  span {las.y.max()-las.y.min():.2f}')
print(f'  z: {las.z.min():.2f} ~ {las.z.max():.2f}  span {las.z.max()-las.z.min():.2f}')

# RGB?
try:
    if 'red' in las.point_format.dimension_names:
        print(f'  red: {las.red.min()}-{las.red.max()}')
        print(f'  green: {las.green.min()}-{las.green.max()}')
        print(f'  blue: {las.blue.min()}-{las.blue.max()}')
except Exception as e:
    print('  no RGB:', e)

# GPS time?
if 'gps_time' in las.point_format.dimension_names:
    gt = np.array(las.gps_time)
    print(f'  gps_time: {gt.min():.3f} ~ {gt.max():.3f}  span {gt.max()-gt.min():.3f}s')

# 强度
if 'intensity' in las.point_format.dimension_names:
    it = np.array(las.intensity)
    print(f'  intensity: {it.min()} ~ {it.max()}  mean {it.mean():.0f}')

# number_of_returns
if 'number_of_returns' in las.point_format.dimension_names:
    nr = np.array(las.number_of_returns)
    print(f'  number_of_returns: {np.bincount(nr)}')

# 高度分布
z = np.array(las.z)
hist, edges = np.histogram(z, bins=10)
print(f'\n  z histogram:')
for h, e1, e2 in zip(hist, edges[:-1], edges[1:]):
    bar = '#' * int(h / hist.max() * 40)
    print(f'    {e1:7.2f} - {e2:7.2f}  {h:>10}  {bar}')

# 点密度: x,y 直方图
x = np.array(las.x)
y = np.array(las.y)
print(f'\n  density: {len(las.x) / ((x.max()-x.min())*(y.max()-y.min())):.0f} pts/m²')
