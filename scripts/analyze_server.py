# -*- coding: utf-8 -*-
"""
analyze_server.py — 点云货物测量分析服务 (本地 HTTP)
提供两个场景的分析:
  - 载货车 (吨袋): truck_cargo_detector.detect_trucks
  - 钢筋 (工字钢): gangjin 单体化分割 (6件)
启动: python analyze_server.py [port=8765]
前端: http://localhost:8765/
"""
import json, os, sys, io
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs


def np_default(o):
    """JSON 序列化 numpy 类型."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "output")

# 预设场景 (文件路径 + 场景类型)
PRESETS = {
    "载货车-吨袋": {
        "path": r"C:\code\coding-test\Project_2026-08-20_11-36-07\载货车\output\载货车_colorized.las",
        "scene": "truck",
    },
    "钢筋-工字钢": {
        "path": r"C:\code\coding-test\Project_2026-08-20_11-36-07\钢筋\output\钢筋_colorized.las",
        "scene": "gangjin",
    },
}


def load_points(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".las", ".laz"):
        import laspy
        las = laspy.read(path)
        pts = np.column_stack([las.x, las.y, las.z])
        if "red" in las.point_format.dimension_names:
            rgb = np.column_stack([las.red, las.green, las.blue]) / 65535.0
        else:
            rgb = None
        return pts, rgb
    # 其他格式: 尝试 open3d
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    rgb = np.asarray(pcd.colors) if pcd.has_colors() else None
    return pts, rgb


def downsample(pts, rgb=None, voxel=0.05):
    comb = (np.floor(pts / voxel).astype(np.int64)
            * np.array([1000000000, 1000000, 1])).sum(1)
    _, idx = np.unique(comb, return_index=True)
    if rgb is not None:
        return pts[idx], rgb[idx]
    return pts[idx], None


def thresh_pts(arr, n):
    if len(arr) > n:
        rng = np.random.RandomState(7)
        sel = rng.choice(len(arr), n, replace=False)
        return arr[sel]
    return arr


# ================= 载货车场景分析 =================
def analyze_truck(path):
    """吨袋场景: 车头锚定 + 货物分离 + 尺寸."""
    sys.path.insert(0, SCRIPT_DIR)
    from truck_analyze import run_analysis as tc_run

    result = tc_run(path)
    return result


# ================= 钢筋场景分析 =================
def analyze_gangjin(path):
    """工字钢场景: 货车 + 货物 + 单体化6件 + 尺寸."""
    sys.path.insert(0, SCRIPT_DIR)
    from gangjin_analyze import run_analysis as gj_run

    result = gj_run(path)
    return result


# ================= HTTP 服务 =================
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/" or url.path == "/index.html":
            # 返回前端页面
            idx = os.path.join(SCRIPT_DIR, "analyze_ui.html")
            if os.path.exists(idx):
                with open(idx, "rb") as f:
                    self._send(200, f.read(), "text/html")
            else:
                self._send(200, "UI not found", "text/plain")
        elif url.path == "/api/presets":
            self._send(200, json.dumps(PRESETS, ensure_ascii=False))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/analyze":
            self._send(404, json.dumps({"error": "not found"}))
            return
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        path = req.get("path", "")
        scene = req.get("scene", "truck")
        log = []

        if not os.path.exists(path):
            self._send(400, json.dumps({"error": f"文件不存在: {path}"}))
            return

        try:
            # 捕获 stdout 作为日志
            buf = io.StringIO()
            old_out, old_err = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = buf
            try:
                if scene == "gangjin":
                    result = analyze_gangjin(path)
                else:
                    result = analyze_truck(path)
            finally:
                sys.stdout, sys.stderr = old_out, old_err
            log = buf.getvalue().splitlines()
            # 合并 stdout 日志 与 模块返回的结构化 log
            mod_log = result.get("log") or []
            result["log"] = mod_log + ([l for l in log if l.strip()] if log else [])
            self._send(200, json.dumps(result, ensure_ascii=False, default=np_default))
        except Exception as e:
            import traceback
            self._send(500, json.dumps({
                "error": str(e),
                "traceback": traceback.format_exc(),
                "log": log,
            }))
            return


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"点云货物测量分析服务: http://localhost:{port}/")
    print(f"预设场景: {list(PRESETS.keys())}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
