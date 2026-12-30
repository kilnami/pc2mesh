"""가짜 43번: 덩어리마다 물체 모델 폴더를 만들고 objects/objects.json 을 쓴다."""
import argparse
import json
import shutil

import _bundle
import _fake
from common import DATA_DIR

_fake.begin("43")
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--min-points", type=int, default=300)
ap.add_argument("--texture-color", choices=["vertex", "scan"], default="vertex")
ap.add_argument("--fill-visual", action="store_true")
ap.add_argument("--reflection", action="store_true")
a = ap.parse_args()
folder = DATA_DIR / a.name
objects = json.loads((folder / "objects.json").read_text())["objects"]
out = folder / "objects"
shutil.rmtree(out, ignore_errors=True)
(out / "models").mkdir(parents=True)
todo = [o for o in objects if o["points"] >= a.min_points]
print(f"[물체] 42번이 나눈 덩어리 {len(objects)}개 중 점 {a.min_points}개 이상 {len(todo)}개를 모델로 만든다 "
      f"(나머지 {len(objects) - len(todo)}개는 구조물에 남는다)")
rows = []
for o in todo:
    name = f"f1_obj_{o['id']:03d}"
    _bundle.write_model(out / "models", name, (-0.2, -0.2, 0.2, 0.2), z=0.5)
    rows.append(dict(name=name, id=o["id"], pose=[1.0 + o["id"], 1.0, 0.0, 0.0, 0.0, 0.0], kind=o["kind"], points=o["points"],
                     visual_triangles=2, collision_triangles=2, texture_px=8))
    print(f"  {name}: 점    500개 → 정리      2 / 보기용      2 / 충돌용     2개 (0초)")
(out / "objects.json").write_text(json.dumps(dict(prefix="f1_obj", objects=rows)))
