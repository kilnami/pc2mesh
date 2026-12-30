"""설정 파일 (pc2mesh_config/v1): 키, 기본값, 검사.

기본값은 번호 스크립트의 기본값과 같다. 설정 파일에 schema 만 적으면 스크립트를 인자 없이 돌린 것과 같다.
resolve 가 돌려주는 것은 실제로 쓰는 설정이다. 다른 키에 따라 정해지는 값 (tiles.density_quantile)도 채워서 result.json 에 그대로 남긴다.
모르는 키나 값은 시작할 때 실패한다 (20분 돌다가 마지막 단계에서 알게 되지 않게).

키는 단계 이름 아래에 둔다 (prepare, normals, segment, objects, tiles). 여기 있는 것은 스크립트의 명령 인자뿐이다.
스크립트 머리의 '바꿔볼 만한 파라미터' (LOS_CANDIDATES 같은 상수)는 스크립트를 고쳐야 넘길 수 있어서 아직 없다.
"""
import json
from pathlib import Path

SCHEMA = "pc2mesh_config/v1"
INPUT_EXTS = (".e57", ".ply", ".pcd", ".las", ".xyz", ".txt")   # loaders.py 가 읽는 형식
TEXTURE_PX_MAX = 8192                                           # 텍스처 예산 (38번 머리말)

# 섹션 → 키 → (기본값, 종류, 지금의 자리). 종류는 _check 가 읽는다. 튜플이면 그 가운데 하나여야 한다
SPEC = {
    "prepare": {
        "voxel": (0.02, "positive", "31번 --voxel"),
        "up": ("z", ("x", "y", "z", "-x", "-y", "-z"), "31번 --up"),
        "scale": (1.0, "positive", "31번 --scale"),
    },
    "normals": {
        "sensor_height": (2.0, "positive", "32번 --sensor-height"),
        "radius": (None, "positive?", "32번 --radius (null 이면 inspect.json 추천값)"),
        "scene": ("auto", ("auto", "room", "open"), "32번 --scene"),
        "final": ("auto", ("auto", "tangent", "virtual", "hybrid"), "32번 --final"),
    },
    "segment": {
        "cam_spacing": (2.0, "positive", "42_objects_sam3.py --cam-spacing"),
        "max_views": (400, "count", "42_objects_sam3.py --max-views"),
        "cam_height": (1.4, "positive", "42_objects_sam3.py --cam-height"),
        "min_views": (2, "count", "42_objects_sam3.py --min-views"),
        "min_coverage": (0.3, "ratio", "42_objects_sam3.py --min-coverage"),
        "gap": (0.10, "positive", "42_objects.py --gap (method 가 geometry 일 때)"),
    },
    "objects": {
        "enabled": (False, "bool", "42·43번을 돌리고 38번에 --with-objects 를 준다"),
        "method": ("sam3", ("sam3", "geometry"), "42_objects_sam3.py, 42_objects.py"),
        "min_points": (300, "count", "43번 --min-points"),
        "reflection": (False, "bool", "43번 --reflection (world.gazebo 가 harmonic 일 때만)"),
    },
    "tiles": {
        "tile_size": (15.0, "positive", "38번 --tile-size"),
        "grid": (None, "grid?", "38번 --grid (예: \"2x2\". null 이면 tile_size 로 계산)"),
        "overlap": (1.0, "positive", "38번 --overlap"),
        "depth": (None, "count?", "38번 --depth"),
        "density_quantile": (None, "ratio?", "38번 --density-quantile (null 이면 물체를 뺄 때 0.01, 아니면 0.05)"),
        "floor_patch": (True, "bool", "38번 --no-floor-patch"),
        "wall_skirt": (True, "bool", "38번 --no-wall-skirt"),
        "floor_support": (False, "bool", "38번 --floor-support"),
        "texture_px": (4096, "texture", "38번 --texture-px"),
        "texture_color": ("vertex", ("vertex", "scan"), "38·43번 --texture-color (scan 이면 31번에 --color-cloud 도 준다)"),
        "fill_visual": (False, "bool", "38·43번 --fill-visual"),
        "visual_total": (None, "count?", "38번 --visual-total"),
        "collision_total": (None, "count?", "38번 --collision-total"),
    },
    "world": {
        "gazebo": ("fortress", ("fortress", "harmonic"), "38번 --gz"),
    },
    "validation": {   # 월드 묶음 검사 (validate). 형식과 메시가 틀린 것은 늘 실패다
        "budget": ("warn", ("warn", "error"), "없음 (예산을 넘은 묶음을 경고로 둘지 실패로 할지)"),
    },
    "libraries": {   # 무거운 세 계산에 쓸 라이브러리. 아직 지금 쓰는 Open3D 만 안다
        "tangent": ("open3d", ("open3d",), "없음 (32번의 tangent 부호 전달)"),
        "simplify": ("open3d", ("open3d",), "없음 (34·38번의 삼각형 줄이기)"),
        "meshfix": ("open3d", ("open3d",), "없음 (34번의 메시 정리)"),
    },
    "gpu": {
        "python": (None, "text?", "PC2MESH_GPU_PYTHON, 플랫폼의 PATROL_SAM3_PYTHON"),
    },
    "run": {
        "tile_workers": (1, "count", "38번 --tile-workers (동시에 만들 타일 수. 남은 메모리에 맞춘다)"),
    },
}
DENSITY_QUANTILE = 0.05           # 33번의 DENSITY_QUANTILE (38번도 인자가 없으면 이 값을 쓴다)
OBJECTS_DENSITY_QUANTILE = 0.01   # 물체를 뺄 때의 밀도 trim (43번 머리말: 0.05 면 구조물 완성도가 96.4% 로 떨어지고 0.01 이면 99.8%)


class ConfigError(Exception):
    """설정이 틀렸다. 글은 사람이 읽는 한 문장이다."""


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check(kind, v):
    """값이 맞으면 None, 아니면 까닭."""
    if isinstance(kind, tuple):
        return None if (v in kind and not isinstance(v, bool)) else "쓸 수 있는 값은 " + ", ".join(json.dumps(k) for k in kind) + " 이다"
    if kind.endswith("?"):
        return None if v is None else _check(kind[:-1], v)
    if kind == "bool":
        return None if isinstance(v, bool) else "true 나 false 여야 한다"
    if kind == "positive":
        return None if _number(v) and v > 0 else "0 보다 큰 수여야 한다"
    if kind == "ratio":
        return None if _number(v) and 0 <= v <= 1 else "0 에서 1 사이의 수여야 한다"
    if kind == "count":
        return None if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else "1 이상의 정수여야 한다"
    if kind == "texture":
        ok = isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= TEXTURE_PX_MAX
        return None if ok else f"1 에서 {TEXTURE_PX_MAX} 사이의 정수여야 한다"
    if kind == "text":
        return None if isinstance(v, str) and v.strip() else "빈 글이 아닌 글이어야 한다"
    if kind == "grid":
        parts = v.lower().split("x") if isinstance(v, str) else []
        return None if len(parts) == 2 and all(p.isdigit() and int(p) >= 1 for p in parts) else '"가로x세로" 꼴이어야 한다 (예: "2x2")'
    raise AssertionError(kind)


def resolve(raw):
    """설정 (JSON 에서 읽은 dict)을 검사하고, 기본값을 채운 전체 설정을 돌려준다."""
    if not isinstance(raw, dict):
        raise ConfigError("설정 파일의 맨 위는 객체여야 한다")
    if raw.get("schema") != SCHEMA:
        raise ConfigError(f'schema 가 "{SCHEMA}" 가 아니다: {json.dumps(raw.get("schema"), ensure_ascii=False)}')
    for section in raw:
        if section != "schema" and section not in SPEC:
            raise ConfigError(f"모르는 키: {section}")
    out = {"schema": SCHEMA}
    for section, keys in SPEC.items():
        given = raw.get(section, {})
        if not isinstance(given, dict):
            raise ConfigError(f"{section} 은 객체여야 한다")
        for key in given:
            if key not in keys:
                raise ConfigError(f"모르는 키: {section}.{key}")
        out[section] = {}
        for key, (default, kind, _where) in keys.items():
            value = given.get(key, default)
            why = _check(kind, value)
            if why:
                raise ConfigError(f"{section}.{key}: {why} (받은 값 {json.dumps(value, ensure_ascii=False)})")
            out[section][key] = value
    if out["objects"]["enabled"] and out["objects"]["method"] == "sam3" and not out["gpu"]["python"]:
        raise ConfigError("objects.method 가 sam3 이면 gpu.python (torch·CUDA 가 있는 파이썬)이 있어야 한다")
    if not out["objects"]["enabled"]:
        out["objects"]["reflection"] = False   # 따로 뺀 물체에만 넣는다. 실제로 쓰는 값이 result.json 에 남게 끈다
    if out["objects"]["reflection"] and out["world"]["gazebo"] != "harmonic":
        raise ConfigError("objects.reflection 은 world.gazebo 가 harmonic 이어야 한다 (fortress 에서는 확인하지 않았다)")
    if out["tiles"]["density_quantile"] is None:
        out["tiles"]["density_quantile"] = OBJECTS_DENSITY_QUANTILE if out["objects"]["enabled"] else DENSITY_QUANTILE
    return out


def load(path):
    """설정 파일을 읽어 resolve 한다."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"설정 파일을 읽지 못했다: {path} ({e.strerror or e})")
    except ValueError as e:
        raise ConfigError(f"설정 파일이 JSON 이 아니다: {path} ({e})")
    return resolve(raw)
