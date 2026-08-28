# -*- coding: utf-8 -*-
"""deliver_trucks_viewer.py — 生成货车识别结果 3D 查看器.
展示所有识别到的货车: 车身(蓝) + 货物(绿), 环境(灰)."""
import json
import os

OUT = r"C:\code\coding-test\measure_demo\output"

with open(rf"{OUT}\detect_truck_final_result.json", "r", encoding="utf-8") as f:
    r = json.load(f)

trucks = r["trucks"]
print(f"货车数: {len(trucks)}")

# 数据组织: 每辆车 = body + cargo, 颜色按车区分
# 车身统一蓝色系, 货物绿色系, 不同车不同明暗
data = {
    "meta": {
        "scene": "载货车-货车识别结果",
        "n_trucks": len(trucks),
        "note": "蓝=车身 绿=货物 每辆货车一组",
    },
    "trucks": [],
}
for ti, t in enumerate(trucks):
    body = t["body_pts"]
    cargo = t["cargo_pts"]
    data["trucks"].append({
        "id": t["id"],
        "length_m": t["length_m"],
        "width_m": t["width_m"],
        "center": t["center"],
        "body_pts": body,
        "cargo_pts": cargo,
        "cargo_count": t["cargo_count"],
    })
    print(f"  {t['id']}: body {len(body):,} + cargo {len(cargo):,}")

jpath = rf"{OUT}\trucks_viewer.json"
with open(jpath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
print(f"输出 -> {jpath} ({os.path.getsize(jpath)/1024/1024:.2f} MB)")
