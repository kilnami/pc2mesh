"""
8단계-1: 월드 색인 만들기 (world_index.json)

38번이 타일 패키지를, 43번이 물체 모델을 만든다. 이 파일은 그 패키지를 훑어서 "무엇이 어디에 있고 얼마나 큰가"를 한 파일에 적는다.
넓은 현장에서는 월드를 통째로 올리지 못하고 영역이나 층으로 골라 올리므로, 파일 내용을 열지 않고도 고를 수 있는 목록이 필요하다
(GIS 의 타일 색인, Autoware 의 나눈 지도 metadata 와 같은 역할).

색인에 적는 것
  levels   층마다: 타일 목록, 바닥 범위(x, y), 높이 범위(z), 삼각형 합, 이 층의 nav2 지도 (--nav2 를 주면)
  tiles    타일마다: 모델 이름, 층, 경계, 높이 범위, 보기용·충돌용 삼각형 수, 텍스처 크기, 파일 크기, 내용 해시, 안에 있는 물체
  objects  물체마다: 모델 이름, 고유 번호(uid), 층, 소속 타일, 월드 상자, 종류(standing/hanging), 점 수, 삼각형 수, 내용 해시
  worlds   패키지의 월드 파일마다: 타일 몇 개, 물체 몇 개를 include 하는지 (world.sdf 는 전부, world_structure.sdf 는 타일만이어야 한다)
  budget   예산(타일 하나의 삼각형·텍스처, 월드 합계, zip 크기)과 타일·월드가 예산 안에 있는지
  checks   어긋난 곳 (층과 모델 이름 접두사가 안 맞음, 소속 타일이 없는 물체, 예산 초과 ...)

고유 번호(uid):
  모델 이름 f1_obj_NNN 은 점 수가 많은 순서라서 분할을 다시 돌리면 같은 물체의 번호가 바뀐다.
  uid(f1-0007)는 월드 상자가 겹치는(3차원 IoU >= MATCH_IOU) 이전 색인의 물체에서 이어받고, 이어받을 물체가 없으면 새 번호를 받는다.
  이전 색인에서 사라진 번호는 retired 에 남겨 다시 쓰지 않는다. 이전 색인은 같은 자리의 world_index.json (--prev 로 바꿈).

tiles.json 은 건드리지 않는다: 플랫폼이 읽는 world_tiles/v1 이라서 필드를 늘리면 플랫폼이 거부할지 알 수 없다.
색인은 그 옆의 따로 읽는 파일이다 (스키마 pc2mesh_world_index/v1).

입력: 타일 패키지 폴더 (38번 결과: tiles.json, models/, 있으면 objects.json), --nav2 로 40번 결과 폴더
출력: <패키지>/world_index.json  (zip 으로 묶으면 함께 들어간다)
실행:
  python 48_world_index.py office3f                                   # data/office3f/tiles
  python 48_world_index.py office3f --pkg data/office3f/tiles_obj --nav2 data/office3f/nav2
"""
import argparse
import hashlib
import importlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from common import DATA_DIR, iou_3d, level_prefix

m38 = importlib.import_module("38_tiles")   # 예산 상수를 한 곳에서 가져온다

# ---- 바꿔볼 만한 파라미터 ----
SCHEMA = "pc2mesh_world_index/v1"
MATCH_IOU = 0.3                    # 이전 색인의 물체로 이어받는 최소 겹침 (월드 상자의 3차원 IoU)
WORLD_VISUAL_MAX = 30_000_000      # 플랫폼 규격: 월드 하나의 보기용 삼각형 합
PACKAGE_MAX_BYTES = 1 << 30        # 플랫폼 규격: zip 1 GB (압축 전 크기로 보수적으로 잰다)
TEXTURE_MAX_PX = 8192              # 플랫폼 규격: 텍스처 한 변 상한


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def folder_digest(folder):
    """폴더 안 모든 파일의 (상대 경로, 해시)를 이름 순으로 이어서 해시 하나로. 파일 하나라도 바뀌면 달라진다."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        h.update(str(f.relative_to(folder)).encode() + b"\0" + sha256_file(f).encode() + b"\n")
    return h.hexdigest()


def folder_bytes(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file())


def count_faces(path):
    with open(path, "rb") as f:
        return sum(1 for line in f if line[:2] == b"f ")


def vertex_range(path):
    """OBJ 꼭짓점 좌표의 (최소, 최대) 각각 길이 3. 꼭짓점이 없으면 None."""
    v = [line.split()[1:4] for line in open(path, "rb") if line[:2] == b"v "]
    if not v:
        return None
    v = np.array(v, dtype=float)
    return v.min(axis=0), v.max(axis=0)


def assign_uids(new_rows, prev_rows, prefix, next_number, iou_min=MATCH_IOU):
    """new_rows 의 물체마다 uid 를 정한다. 겹침이 큰 쌍부터 이전 물체와 한 쌍씩 이어 받고, 남은 물체는 새 번호.
    돌려주는 것: (new_rows 순서의 uid 목록, 다음에 쓸 번호, 이어받지 못해 사라진 이전 uid 목록)"""
    pairs = sorted(((iou_3d(a["bbox"], b["bbox"]), i, j) for i, a in enumerate(new_rows) for j, b in enumerate(prev_rows)),
                   reverse=True)
    uid, used_prev = [None] * len(new_rows), set()
    for iou, i, j in pairs:
        if iou < iou_min:
            break
        if uid[i] is None and j not in used_prev:
            uid[i] = prev_rows[j]["uid"]
            used_prev.add(j)
    for i in range(len(uid)):
        if uid[i] is None:
            uid[i] = f"{prefix}-{next_number:04d}"
            next_number += 1
    retired = [prev_rows[j]["uid"] for j in range(len(prev_rows)) if j not in used_prev]
    return uid, next_number, retired


def tile_entry(pkg, row):
    folder = pkg / "models" / row["model"]
    visual, collision = folder / "visual.obj", folder / "collision.obj"
    zr = vertex_range(collision)
    texture = folder / f"texture_{row['model']}.jpg"
    return dict(model=row["model"], level=row["level"], bounds=row["bounds"],
                z_range=[round(float(zr[0][2]), 3), round(float(zr[1][2]), 3)] if zr else None,
                visual_triangles=count_faces(visual), collision_triangles=count_faces(collision),
                texture_px=list(Image.open(texture).size) if texture.exists() else None,
                bytes=folder_bytes(folder), sha256=folder_digest(folder))


def object_entry(pkg, row):
    folder = pkg / "models" / row["name"]
    lo, hi = vertex_range(folder / "collision.obj")
    pose = np.array(row["pose"][:3], float)   # 모델 원점의 월드 위치. 메시는 그 원점 기준 좌표
    bbox = [round(float(v), 3) for v in np.concatenate([lo + pose, hi + pose])]
    return dict(model=row["name"], bbox=bbox, pose=row["pose"], size=row["size"], kind=row["kind"], points=row["points"],
                visual_triangles=row["visual_triangles"], collision_triangles=row["collision_triangles"],
                bytes=folder_bytes(folder), sha256=folder_digest(folder))


def tile_of(point_xy, tiles):
    """xy 점이 들어 있는 타일. 경계 위·바깥이면 가장 가까운 타일 (물체가 스캔 가장자리에 걸칠 수 있다)."""
    x, y = point_xy
    best = None
    for t in tiles:
        x0, y0, x1, y1 = t["bounds"]
        d = max(x0 - x, 0, x - x1) ** 2 + max(y0 - y, 0, y - y1) ** 2
        if best is None or d < best[0]:
            best = (d, t["model"])
    return best[1]


def world_entry(path, tile_names, object_names):
    """월드 파일 하나가 include 하는 타일·물체 수. 어느 쪽도 아닌 모델(알 수 없는 것)은 따로 센다."""
    inc = re.findall(r"<uri>model://([^<]+)</uri>", path.read_text())
    return dict(file=path.name, tiles=sum(m in tile_names for m in inc), objects=sum(m in object_names for m in inc),
                unknown=sum(m not in tile_names and m not in object_names for m in inc))


def nav2_entry(path):
    text = path.read_text()
    res = float(re.search(r"^resolution:\s*([-\d.eE]+)", text, re.M).group(1))
    org = [float(v) for v in re.search(r"^origin:\s*\[([^\]]*)\]", text, re.M).group(1).split(",")]
    image = path.parent / re.search(r"^image:\s*(\S+)", text, re.M).group(1)
    with open(image, "rb") as f:
        assert f.readline().strip() == b"P5", f"{image} 는 P5 pgm 이 아니다"
        w, h = (int(v) for v in f.readline().split())
    return dict(yaml=path.name, image=image.name, resolution=res, origin=org, size_cells=[w, h],
                sha256=sha256_file(image), yaml_sha256=sha256_file(path))


def build_index(pkg, nav2_dir=None, prev=None):
    """패키지 폴더를 훑어 색인(dict)을 만든다. prev 는 이전 색인(dict)이나 None."""
    pkg = Path(pkg)
    tiles_json = json.loads((pkg / "tiles.json").read_text())
    tiles = [tile_entry(pkg, r) for r in tiles_json["tiles"]]
    obj_path = pkg / "objects.json"
    obj_json = json.loads(obj_path.read_text()) if obj_path.exists() else dict(objects=[])
    objects = [object_entry(pkg, r) for r in obj_json["objects"]]

    levels = sorted({t["level"] for t in tiles})
    level_of_obj = obj_json.get("level", levels[0] if len(levels) == 1 else None)   # 43번이 적은 층. 옛 파일은 단일 층으로 본다
    prev_objects = [o for o in (prev or {}).get("objects", []) if o.get("level") == level_of_obj]
    next_numbers = dict((prev or {}).get("uid_next", {}))
    pref = level_prefix(level_of_obj) if level_of_obj else "f1"
    uids, next_numbers[pref], retired = assign_uids(objects, prev_objects, pref, next_numbers.get(pref, 1))
    for o, u in zip(objects, uids):
        o.update(uid=u, level=level_of_obj, tile=tile_of(((o["bbox"][0] + o["bbox"][3]) / 2, (o["bbox"][1] + o["bbox"][4]) / 2), tiles))
    objects.sort(key=lambda o: o["uid"])
    for t in tiles:
        t["objects"] = [o["model"] for o in objects if o["tile"] == t["model"]]
    retired_all = sorted(set((prev or {}).get("retired", [])) | set(retired) - set(uids))

    nav2 = [nav2_entry(p) for p in sorted(Path(nav2_dir).glob("*.yaml"))] if nav2_dir else []
    level_rows = []
    for lv in levels:
        ts = [t for t in tiles if t["level"] == lv]
        zs = [t["z_range"] for t in ts if t["z_range"]]
        level_rows.append(dict(
            level=lv, tiles=[t["model"] for t in ts],
            bounds=[min(t["bounds"][0] for t in ts), min(t["bounds"][1] for t in ts),
                    max(t["bounds"][2] for t in ts), max(t["bounds"][3] for t in ts)],
            z_range=[min(z[0] for z in zs), max(z[1] for z in zs)] if zs else None,
            visual_triangles=sum(t["visual_triangles"] for t in ts), collision_triangles=sum(t["collision_triangles"] for t in ts),
            objects=sum(1 for o in objects if o["level"] == lv),
            nav2=nav2 if len(levels) == 1 else [],   # 층이 하나일 때만 이 층의 지도로 붙인다 (여러 층이면 어느 층 것인지 알 수 없다)
            connectors=[]))   # 층 사이 계단·엘리베이터는 아직 찾지 않는다

    tile_names, object_names = {t["model"] for t in tiles}, {o["model"] for o in objects}
    worlds = [world_entry(w, tile_names, object_names) for w in sorted(pkg.glob("*.sdf"))]
    problems = []
    for w in worlds:
        if w["unknown"]:
            problems.append(f"{w['file']} 이 목록에 없는 모델 {w['unknown']}개를 include 한다")
        if w["file"] == "world.sdf" and (w["tiles"] != len(tiles) or w["objects"] != len(objects)):
            problems.append(f"world.sdf 가 타일 {w['tiles']}/{len(tiles)}개, 물체 {w['objects']}/{len(objects)}개만 include 한다")
        if w["file"] == "world_structure.sdf" and (w["tiles"] != len(tiles) or w["objects"] != 0):
            problems.append(f"world_structure.sdf 는 타일 {len(tiles)}개만 include 해야 한다 (타일 {w['tiles']}개, 물체 {w['objects']}개)")
    for t in tiles:
        if not t["model"].startswith(level_prefix(t["level"]) + "_"):
            problems.append(f"타일 {t['model']} 의 이름 접두사가 층 {t['level']} 과 다르다")
        if t["visual_triangles"] > m38.VISUAL_MAX:
            problems.append(f"타일 {t['model']} 보기용 삼각형 {t['visual_triangles']:,}개 > 예산 {m38.VISUAL_MAX:,}")
        if t["collision_triangles"] > m38.COLLISION_MAX:
            problems.append(f"타일 {t['model']} 충돌용 삼각형 {t['collision_triangles']:,}개 > 예산 {m38.COLLISION_MAX:,}")
        if t["texture_px"] and max(t["texture_px"]) > TEXTURE_MAX_PX:
            problems.append(f"타일 {t['model']} 텍스처 {t['texture_px']} > {TEXTURE_MAX_PX}")
    for o in objects:
        if level_of_obj and not o["model"].startswith(level_prefix(level_of_obj) + "_"):
            problems.append(f"물체 {o['model']} 의 이름 접두사가 층 {level_of_obj} 과 다르다")
    if len({o["uid"] for o in objects}) != len(objects):
        problems.append("물체 uid 가 겹친다")
    vis_total = sum(t["visual_triangles"] for t in tiles)
    pkg_bytes = sum(p.stat().st_size for p in pkg.rglob("*") if p.is_file() and p.name != "world_index.json")
    if vis_total > WORLD_VISUAL_MAX:
        problems.append(f"월드 보기용 삼각형 합 {vis_total:,}개 > 예산 {WORLD_VISUAL_MAX:,}")
    if pkg_bytes > PACKAGE_MAX_BYTES:
        problems.append(f"패키지 {pkg_bytes / 2 ** 20:.0f} MB > {PACKAGE_MAX_BYTES / 2 ** 20:.0f} MB")

    return dict(
        schema=SCHEMA, generated=datetime.now().isoformat(timespec="seconds"), package=pkg.name,
        tiles_schema=tiles_json.get("schema"),
        budget=dict(tile_visual_triangles=m38.VISUAL_MAX, tile_collision_triangles=m38.COLLISION_MAX, texture_px=TEXTURE_MAX_PX,
                    world_visual_triangles=WORLD_VISUAL_MAX, package_bytes=PACKAGE_MAX_BYTES),
        totals=dict(levels=len(levels), tiles=len(tiles), objects=len(objects), visual_triangles=vis_total,
                    collision_triangles=sum(t["collision_triangles"] for t in tiles),
                    object_visual_triangles=sum(o["visual_triangles"] for o in objects), package_bytes=pkg_bytes),
        levels=level_rows, worlds=worlds, tiles=tiles, objects=objects, uid_next=next_numbers, retired=retired_all,
        checks=dict(ok=not problems, problems=problems))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="data/ 아래 폴더 이름")
    parser.add_argument("--pkg", help="타일 패키지 폴더 (기본: data/<이름>/tiles)")
    parser.add_argument("--nav2", help="40번이 만든 nav2 지도 폴더 (층이 하나일 때 그 층에 붙인다)")
    parser.add_argument("--prev", help="이전 색인 (기본: 패키지 폴더의 world_index.json). 물체 uid 를 이어받는다")
    parser.add_argument("--out", help="출력 파일 (기본: <패키지>/world_index.json)")
    args = parser.parse_args()
    pkg = Path(args.pkg) if args.pkg else DATA_DIR / args.name / "tiles"
    out = Path(args.out) if args.out else pkg / "world_index.json"
    prev_path = Path(args.prev) if args.prev else out
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else None
    if prev and prev.get("schema") != SCHEMA:
        raise SystemExit(f"{prev_path} 는 {SCHEMA} 가 아니다 ({prev.get('schema')})")
    index = build_index(pkg, args.nav2, prev)
    out.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")

    t = index["totals"]
    print(f"[색인] {pkg}: 층 {t['levels']}개, 타일 {t['tiles']}개, 물체 {t['objects']}개 → {out}")
    for lv in index["levels"]:
        z = f"z {lv['z_range'][0]:.2f} ~ {lv['z_range'][1]:.2f} m" if lv["z_range"] else "z 알 수 없음"
        print(f"  층 {lv['level']}: 타일 {len(lv['tiles'])}개, {z}, 보기용 {lv['visual_triangles']:,}개 / 충돌용 {lv['collision_triangles']:,}개, "
              f"물체 {lv['objects']}개, nav2 지도 {len(lv['nav2'])}장")
    for w in index["worlds"]:
        print(f"  월드 {w['file']}: 타일 {w['tiles']}개, 물체 {w['objects']}개")
    for tl in index["tiles"]:
        print(f"  {tl['model']}: 보기용 {tl['visual_triangles']:,}개, 충돌용 {tl['collision_triangles']:,}개, 물체 {len(tl['objects'])}개, "
              f"{tl['bytes'] / 2 ** 20:.0f} MB")
    if prev:
        kept = sum(1 for o in index["objects"] if o["uid"] in {p["uid"] for p in prev.get("objects", [])})
        print(f"[uid] 이전 색인의 물체 {len(prev.get('objects', []))}개 중 {kept}개를 이어받음, 새 번호 {len(index['objects']) - kept}개, "
              f"사라진 번호 누계 {len(index['retired'])}개")
    print(f"[예산] 월드 보기용 {t['visual_triangles']:,}개 (상한 {WORLD_VISUAL_MAX:,}), 패키지 {t['package_bytes'] / 2 ** 20:.0f} MB")
    c = index["checks"]
    print("[확인] 모두 맞음" if c["ok"] else "[확인] 어긋난 곳 " + str(len(c["problems"])) + "개\n  " + "\n  ".join(c["problems"]))


if __name__ == "__main__":
    main()
