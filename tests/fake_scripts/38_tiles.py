"""가짜 38번: tiles/ 에 월드 묶음을, 그 옆에 tiles_report.json 을 쓴다.

환경 변수
  FAKE_COLLISION   첫 타일의 충돌용 삼각형 수 (예산 검사 시험)
  FAKE_VISUAL_FIT  0 이면 첫 타일의 visual_ok 를 false 로 적는다
  FAKE_SEAM_GAP    둘째 타일의 바닥을 경계에서 이만큼 [m] 띄운다 (바닥 이음매 경고 시험)
  FAKE_BAD_REPORT  tiles_report.json 의 타일 줄에서 이름을 뺀다 (껍데기가 모르는 모양)
"""
import argparse
import json
import os
import shutil

import _bundle
import _fake
from common import DATA_DIR

_fake.begin("38")
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--grid")
ap.add_argument("--tile-size", type=float, default=15.0)
ap.add_argument("--overlap", type=float, default=1.0)
ap.add_argument("--depth", type=int)
ap.add_argument("--visual-total", type=int)
ap.add_argument("--collision-total", type=int)
ap.add_argument("--no-floor-patch", action="store_true")
ap.add_argument("--no-wall-skirt", action="store_true")
ap.add_argument("--density-quantile", type=float)
ap.add_argument("--gz", choices=["fortress", "harmonic"], default="fortress")
ap.add_argument("--with-objects", action="store_true")
ap.add_argument("--floor-support", action="store_true")
ap.add_argument("--texture-px", type=int, default=4096)
ap.add_argument("--tile-workers", type=int, default=1)
ap.add_argument("--texture-color", choices=["vertex", "scan"], default="vertex")
ap.add_argument("--fill-visual", action="store_true")
a = ap.parse_args()
folder = DATA_DIR / a.name
nx = int(a.grid.split("x")[0]) if a.grid else 2
names = [f"f1_struct_x{i}y0" for i in range(nx)]
tiles = [(n, (4.0 * i, 0.0, 4.0 * (i + 1), 4.0)) for i, n in enumerate(names)]
print(f"[나누기] 가로 {nx} x 세로 1, 타일 {nx}개 (만들 것 {nx}개)")
collision = int(os.environ.get("FAKE_COLLISION", "2"))
gap = float(os.environ.get("FAKE_SEAM_GAP", "0"))
models = {names[0]: dict(collision_triangles=collision)}
if gap and nx > 1:
    models[names[1]] = dict(visual_bounds=(4.0 + gap, 0.0, 8.0, 4.0))
objects = []
if a.with_objects:
    objects = [(o["name"], tuple(o["pose"][:2])) for o in json.loads((folder / "objects" / "objects.json").read_text())["objects"]]
out = folder / "tiles"
shutil.rmtree(out, ignore_errors=True)
for i, n in enumerate(names if a.tile_workers == 1 else reversed(names), 1):   # 동시에 만들면 끝난 차례로 나온다
    print(f"\n===== {n} =====")
    print("  (0초)")
    if a.tile_workers > 1:
        print(f"[동시] 타일 {i}/{nx}개 끝")
_bundle.write_world(out, tiles, objects, name=f"{a.name}_world", models=models)
rows = [dict(name=n, bounds=list(b), visual_triangles=2, collision_triangles=collision if i == 0 else 2, texture_px=a.texture_px,
             visual_ok=not (i == 0 and os.environ.get("FAKE_VISUAL_FIT") == "0"), collision_ok=True, seconds=0)
        for i, (n, b) in enumerate(tiles)]
if os.environ.get("FAKE_BAD_REPORT"):
    rows = [{k: v for k, v in row.items() if k != "name"} for row in rows]
seams = [dict(pair=f"{names[i]} | {names[i + 1]}", kind=k, touch=0.99, hole=0.0) for i in range(nx - 1) for k in ("visual", "collision")]
(folder / "tiles_report.json").write_text(json.dumps(dict(
    tiles=rows, seams=seams, totals=dict(visual_triangles=2 * nx, collision_triangles=collision + 2 * (nx - 1)),
    objects=dict(count=len(objects)))))
print(f"  world.sdf, tiles.json, models/ (0초)")
