# 任务说明:载货车点云货物尺寸测量原型

## 背景
- 项目:大港分公司件杂货堆场 - 激光雷达货物尺寸自动测量
- 现有数据:SLAM 移动扫描生成的点云,设备 SHARE SLAM S20,激光雷达 MID-360
- 测试场景:`C:\code\coding-test\Project_2026-08-20_11-36-07\载货车`
- 输入文件(载货车场景,挑体积小的跑):
  - `载货车_colorized.pcd` (549 MB) ← **优先用这个**
  - 或 `载货车_uncolorized.pcd` (492 MB)
- 输出数据格式:PLY/PCD/LAS/E57 都可,优先 PCD/PLY(Open3D 直接读)
- 设备包围盒:134m × 134m × 134m(全场景,包含地面与设备本身)

## 目标(分阶段,先做 1+2)

### 1. 离地剔除 + 场景归一化
- 读 ply/pcd
- 用 RANSAC 拟合地面平面(z 最大平面),剔除地面点
- 把场景按 z=0 重新归一化(车底盘/货物底部为基准)
- 输出:地面点云(可视化用) + 场景点云

### 2. 启发式分车/货 + 货物 OBB 测量
- DBSCAN 欧式聚类(eps=0.15, min_points=200 起步,可调)
- 启发式规则识别"车体"和"货物":
  - 车体:长宽比 > 2.5(卡车形态)AND 高度 < 2.0m AND 包含连续大面积平面
  - 货物:其他聚类,优先保留离车体 0.1-1.5m 高度范围、有明显边界的
- 对每个货物聚类:
  - RANSAC 拟合底面(假设 z_min 是底面)→ 补全底部遮挡
  - 计算 OBB(主成分分析/最小包围盒)
  - 输出 (length, width, height) 厘米单位
- 同时输出车辆聚类的 OBB 作为对照

### 3. JSON 报告
```json
{
  "scene": "载货车",
  "device": "SHARE SLAM S20 / MID-360",
  "total_points": 12345678,
  "ground_points": 1234567,
  "vehicle": {
    "id": "V1",
    "point_count": 12345,
    "obb": {"length_cm": 1234, "width_cm": 234, "height_cm": 145, "center": [x,y,z]},
    "method": "启发式+DBSCAN"
  },
  "cargoes": [
    {
      "id": "C1",
      "point_count": 5678,
      "obb": {"length_cm": 234, "width_cm": 123, "height_cm": 89, "center": [x,y,z]},
      "method": "OBB+RANSAC底面",
      "confidence": 0.85
    }
  ],
  "notes": "..."
}
```

## 严格要求

1. **必须跑通**:在 载货车_colorized.pcd 上端到端跑完,生成 JSON
2. **必须有可视化**:输出 PNG,俯视图,不同颜色区分车/货/地面,带 OBB 框
3. **代码模块化**:
   - `cargo_measure_demo.py` — 主流程
   - `self_test.py` — 跑机械设备 / 钢筋 等其他场景做对照
   - `visualize.py` — 可视化(俯视+侧视+3D)
4. **不写假数据**:如果某些步骤跑不通,要在 JSON notes 里如实说明,不要伪造数字
5. **输出位置**:`C:\code\coding-test\measure_demo\output\`

## 已知风险(给 Claude 的提示)
- 940MB pcd 加载慢,可以先下采样到 5cm 网格做原型
- MID-360 在金属反光面点云稀疏,车辆底盘可能大片缺失
- SLAM 移动扫描的全局坐标是设备起点为原点的相对坐标,z 不一定是高度
- 用 `o3d.geometry.PointCloud.voxel_down_sample(voxel_size=0.05)` 加速

## 实物数据预分析(已跑过,Claude 直接用)
文件: 载货车_uncolorized.las (laspy 读)
- **总点数**: 20,991,829 (~21M)
- **XYZ 范围**: x [-52.96, 71.75] 124.7m, y [-59.29, 75.13] 134.4m, z [-1.87, 20.23] 22.1m
- **点密度**: 1252 pts/m²(数据质量好)
- **字段**: X/Y/Z, intensity, return_number, classification, gps_time, red/green/blue, **NormalX/Y/Z**(有法向量,直接可用!)
- **gps_time**: 1471229746.37 ~ 1471229917.27(170.9s 扫描窗口,unix 时间戳 2016-08-15)
- **Z 高度直方图**(关键):
  - [-1.87, 0.34] → 5,855,484 点 (28%, **地面**)
  - [0.34, 2.55] → 2,107,133 点 (10%, **车体底盘/货箱底**)
  - [2.55, 9.18] → 4,633,241 点 (22%, **车体侧壁 + 散件货物**)
  - [9.18, 13.60] → 7,659,753 点 (36%, **大型货物/堆叠货物 — 这一段最关键!**)
  - [13.60, 20.23] → 737,058 点 (4%, **设备自身/顶棚/吊臂**)
- **结论**: 货物主体在 9-14m 高度,扫描时设备可能在 ~13m(高空作业平台/驾驶舱高度)
- **建议 DBSCAN**: eps=0.5, min_points=300(因为点云密度高,5cm 间距下密度达 1252/m²)

## 完成后回报
- 跑通截图(JSON 内容 + 可视化 PNG)
- 关键代码段(PCA / RANSAC / 聚类参数)
- 已知问题(遗留的)
- 跑通耗时

## 工具
- Open3D 0.19, numpy 2.4, sklearn 1.9, matplotlib 3.11, laspy 2.7(都已装)
- Python 3.11.15
- 工作目录: C:\code\coding-test(可写)
- 输出目录: C:\code\coding-test\measure_demo\output(可写)
