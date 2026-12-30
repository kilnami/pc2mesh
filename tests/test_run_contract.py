"""
실행 계약 시험: pc2mesh run / validate / check 가 계약대로 움직이는지 본다.

번호 스크립트 자리에는 fake_scripts/ 의 가짜가 들어간다 (같은 이름, 같은 인자, 같은 출력 글. 계산은 하지 않는다).
그래서 전체가 1분 안에 끝난다. 진짜 스크립트로 끝까지 도는지는 test_run_synth.py 가 본다.

여기서 보는 것
  설정        기본값이 번호 스크립트의 기본값과 같고, 모르는 키·값은 시작할 때 걸린다
  run         진행 줄, result.json, 끝나는 값 (0 / 1 / 2), 스크립트에 넘기는 인자, 경고, 취소 (SIGTERM)
  validate    월드 묶음 계약의 규칙마다 깨진 묶음 하나

실행:
  pytest tests/test_run_contract.py
"""
import ast
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))   # pc2mesh 패키지 (저장소 맨 위)

import _bundle  # noqa: E402
from pc2mesh import config, validate  # noqa: E402

ENV = {k: v for k, v in os.environ.items() if not k.startswith(("FAKE_", "PC2MESH_"))}
ENV.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
TILES = [("f1_struct_x0y0", (0.0, 0.0, 4.0, 4.0)), ("f1_struct_x1y0", (4.0, 0.0, 8.0, 4.0))]


# ── 설정 ──────────────────────────────────────────────────────────────────────────────────────────

ARGS = {   # 설정 키 → (스크립트, 그 값이 가는 인자)
    ("prepare", "voxel"): ("31_prepare.py", "--voxel"),
    ("prepare", "up"): ("31_prepare.py", "--up"),
    ("prepare", "scale"): ("31_prepare.py", "--scale"),
    ("normals", "sensor_height"): ("32_clean_normals.py", "--sensor-height"),
    ("normals", "radius"): ("32_clean_normals.py", "--radius"),
    ("normals", "scene"): ("32_clean_normals.py", "--scene"),
    ("normals", "final"): ("32_clean_normals.py", "--final"),
    ("segment", "cam_spacing"): ("42_objects_sam3.py", "--cam-spacing"),
    ("segment", "max_views"): ("42_objects_sam3.py", "--max-views"),
    ("segment", "cam_height"): ("42_objects_sam3.py", "--cam-height"),
    ("segment", "min_views"): ("42_objects_sam3.py", "--min-views"),
    ("segment", "min_coverage"): ("42_objects_sam3.py", "--min-coverage"),
    ("segment", "gap"): ("42_objects.py", "--gap"),
    ("objects", "min_points"): ("43_object_models.py", "--min-points"),
    ("tiles", "tile_size"): ("38_tiles.py", "--tile-size"),
    ("tiles", "grid"): ("38_tiles.py", "--grid"),
    ("tiles", "overlap"): ("38_tiles.py", "--overlap"),
    ("tiles", "depth"): ("38_tiles.py", "--depth"),
    ("tiles", "density_quantile"): ("38_tiles.py", "--density-quantile"),
    ("tiles", "texture_px"): ("38_tiles.py", "--texture-px"),
    ("tiles", "texture_color"): ("38_tiles.py", "--texture-color"),
    ("tiles", "visual_total"): ("38_tiles.py", "--visual-total"),
    ("tiles", "collision_total"): ("38_tiles.py", "--collision-total"),
    ("world", "gazebo"): ("38_tiles.py", "--gz"),
    ("run", "tile_workers"): ("38_tiles.py", "--tile-workers"),
}
FLAGS = {   # 켜고 끄는 설정 키 → (스크립트, 깃발, 깃발을 줄 때의 설정 값)
    ("objects", "reflection"): ("43_object_models.py", "--reflection", True),
    ("tiles", "floor_patch"): ("38_tiles.py", "--no-floor-patch", False),
    ("tiles", "wall_skirt"): ("38_tiles.py", "--no-wall-skirt", False),
    ("tiles", "floor_support"): ("38_tiles.py", "--floor-support", True),
    ("tiles", "fill_visual"): ("38_tiles.py", "--fill-visual", True),
}


def script_arguments(path):
    """스크립트의 add_argument 를 읽는다: {인자: (기본값, choices)}. 기본값이 상수 이름이면 스크립트 맨 위의 대입에서 찾는다."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    out = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        if not (node.args and isinstance(node.args[0], ast.Constant)):
            continue
        keywords = {k.arg: k.value for k in node.keywords}
        default = keywords.get("default")
        if isinstance(default, ast.Name):
            default = constants[default.id]
        elif default is not None:
            default = ast.literal_eval(default)
        choices = ast.literal_eval(keywords["choices"]) if "choices" in keywords else None
        out[node.args[0].value] = (default, choices, ast.literal_eval(keywords["action"]) if "action" in keywords else None)
    return out


def test_config_keys_all_have_a_place():
    """설정 키마다 가는 자리가 있다 (스크립트 인자이거나, 껍데기가 직접 읽는 키)."""
    own = {("objects", "enabled"), ("objects", "method"), ("libraries", "tangent"), ("libraries", "simplify"),
           ("libraries", "meshfix"), ("gpu", "python"), ("validation", "budget")}
    keys = {(section, key) for section, entries in config.SPEC.items() for key in entries}
    assert keys == set(ARGS) | set(FLAGS) | own


@pytest.mark.parametrize("key", sorted(ARGS), ids=".".join)
def test_config_default_matches_the_script(key):
    """기본값이 번호 스크립트의 기본값과 같다. 스크립트의 기본값이 바뀌면 여기서 걸린다."""
    script, flag = ARGS[key]
    arguments = script_arguments(ROOT / script)
    assert flag in arguments, f"{script} 에 {flag} 인자가 없다 (이름이 바뀌었나?)"
    default, choices, _action = arguments[flag]
    spec_default, kind, _where = config.SPEC[key[0]][key[1]]
    assert spec_default == default, f"{'.'.join(key)} 의 기본값이 {script} {flag} 와 다르다"
    if choices is not None:
        assert isinstance(kind, tuple) and set(kind) == set(choices), f"{'.'.join(key)} 에 쓸 수 있는 값이 {script} {flag} 와 다르다"


@pytest.mark.parametrize("key", sorted(FLAGS), ids=".".join)
def test_config_flag_matches_the_script(key):
    script, flag, when = FLAGS[key]
    arguments = script_arguments(ROOT / script)
    assert flag in arguments and arguments[flag][2] == "store_true", f"{script} 에 켜는 인자 {flag} 가 없다"
    assert config.SPEC[key[0]][key[1]][0] is (not when), f"{'.'.join(key)} 의 기본값이 {flag} 를 주지 않은 것과 다르다"


def test_config_fills_defaults():
    cfg = config.resolve({"schema": config.SCHEMA, "tiles": {"tile_size": 10}})
    assert set(cfg) == {"schema", *config.SPEC}
    assert cfg["tiles"]["tile_size"] == 10 and cfg["tiles"]["texture_px"] == 4096
    assert cfg["objects"] == {"enabled": False, "method": "sam3", "min_points": 300, "reflection": False}
    assert cfg["gpu"] == {"python": None} and cfg["run"] == {"tile_workers": 1}


def test_density_quantile_follows_objects():
    """물체를 빼면 밀도 trim 은 0.01 이고, 적어 주면 그 값이다. 설정에 실제로 쓰는 값이 남는다."""
    def quantile(**raw):
        return config.resolve({"schema": config.SCHEMA, "gpu": {"python": "/usr/bin/python3"}, **raw})["tiles"]["density_quantile"]

    assert quantile() == 0.05
    assert quantile(objects={"enabled": True}) == 0.01
    assert quantile(objects={"enabled": True}, tiles={"density_quantile": 0.03}) == 0.03
    assert quantile(tiles={"density_quantile": 0.03}) == 0.03
    constants = [node.value.value for node in ast.parse((ROOT / "33_reconstruct_eval.py").read_text(encoding="utf-8")).body
                 if isinstance(node, ast.Assign) and node.targets[0].id == "DENSITY_QUANTILE"]
    assert constants == [config.DENSITY_QUANTILE], "33번의 기본값이 바뀌었다"


@pytest.mark.parametrize("raw, needle", [
    ([], "객체"),
    ({}, "schema"),
    ({"schema": "pc2mesh_config/v2"}, "schema"),
    ({"schema": config.SCHEMA, "tile": {}}, "모르는 키: tile"),
    ({"schema": config.SCHEMA, "tiles": {"size": 15}}, "모르는 키: tiles.size"),
    ({"schema": config.SCHEMA, "tiles": 15}, "tiles 은 객체"),
    ({"schema": config.SCHEMA, "tiles": {"tile_size": 0}}, "tiles.tile_size"),
    ({"schema": config.SCHEMA, "tiles": {"tile_size": "15"}}, "tiles.tile_size"),
    ({"schema": config.SCHEMA, "tiles": {"texture_px": 16384}}, "tiles.texture_px"),
    ({"schema": config.SCHEMA, "tiles": {"grid": "2by2"}}, "tiles.grid"),
    ({"schema": config.SCHEMA, "tiles": {"floor_patch": 1}}, "tiles.floor_patch"),
    ({"schema": config.SCHEMA, "tiles": {"density_quantile": 1.5}}, "tiles.density_quantile"),
    ({"schema": config.SCHEMA, "objects": {"enabled": "yes"}}, "objects.enabled"),
    ({"schema": config.SCHEMA, "objects": {"method": "magic"}}, "objects.method"),
    ({"schema": config.SCHEMA, "objects": {"enabled": True}}, "gpu.python"),
    ({"schema": config.SCHEMA, "world": {"gazebo": "garden"}}, "world.gazebo"),
    ({"schema": config.SCHEMA, "objects": {"enabled": True, "method": "geometry", "reflection": True}}, "harmonic"),
    ({"schema": config.SCHEMA, "libraries": {"tangent": "geogram"}}, "libraries.tangent"),
    ({"schema": config.SCHEMA, "run": {"tile_workers": 0}}, "run.tile_workers"),
    ({"schema": config.SCHEMA, "run": {"tile_workers": 2.0}}, "run.tile_workers"),
    ({"schema": config.SCHEMA, "run": {"tile_workers": True}}, "run.tile_workers"),
    ({"schema": config.SCHEMA, "gpu": {"python": ""}}, "gpu.python"),
    ({"schema": config.SCHEMA, "validation": {"budget": "ignore"}}, "validation.budget"),
])
def test_config_rejects(raw, needle):
    with pytest.raises(config.ConfigError) as e:
        config.resolve(raw)
    assert needle in str(e.value)


def test_config_geometry_needs_no_gpu():
    cfg = config.resolve({"schema": config.SCHEMA, "objects": {"enabled": True, "method": "geometry"}})
    assert cfg["gpu"]["python"] is None


# ── run: 가짜 스크립트로 ──────────────────────────────────────────────────────────────────────────

class Repo:
    """가짜 번호 스크립트와 pc2mesh 패키지를 복사해 둔 임시 저장소. 패키지는 자기 옆의 스크립트를 부른다."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.path = tmp / "repo"
        shutil.copytree(HERE / "fake_scripts", self.path, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(HERE / "_bundle.py", self.path)
        shutil.copytree(ROOT / "pc2mesh", self.path / "pc2mesh", ignore=shutil.ignore_patterns("__pycache__"))
        self.input = tmp / "in" / "room.ply"
        self.input.parent.mkdir()
        self.input.write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
        self.work, self.out = tmp / "work", tmp / "out"
        self.calls, self.pids = tmp / "calls.jsonl", tmp / "pids.json"
        gpu = self.path / "gpu-python"   # 가짜 GPU 파이썬: 준비 확인 (-c) 은 FAKE_PROBE_EXIT 로 끝나고, 스크립트는 진짜 파이썬으로 돌린다
        gpu.write_text(f'#!/bin/sh\nif [ "$1" = "-c" ]; then exit "${{FAKE_PROBE_EXIT:-0}}"; fi\nexec "{sys.executable}" "$@"\n')
        gpu.chmod(0o755)
        self.gpu_python = str(gpu)

    def config(self, **sections):
        path = self.tmp / "config.json"
        path.write_text(json.dumps({"schema": config.SCHEMA, **sections}), encoding="utf-8")
        return path

    def env(self, extra=None):
        return {**ENV, "FAKE_CALLS": str(self.calls), "FAKE_PIDS": str(self.pids), **(extra or {})}

    def command(self, *args):
        return [sys.executable, "-m", "pc2mesh", *map(str, args)]

    def cli(self, *args, env=None):
        return subprocess.run(self.command(*args), cwd=self.path, env=self.env(env), capture_output=True, text=True, timeout=120)

    def run_args(self, cfg=None, **paths):
        return ("run", "--input", paths.get("input", self.input), "--work", paths.get("work", self.work),
                "--out", paths.get("out", self.out), "--config", cfg or self.config())

    def run(self, cfg=None, env=None, **paths):
        return self.cli(*self.run_args(cfg, **paths), env=env)

    def result(self, out=None):
        return json.loads(((out or self.out) / "result.json").read_text(encoding="utf-8"))

    def called(self):
        """불린 스크립트: [(번호, 인자 목록, 기록)] 을 불린 차례로."""
        if not self.calls.is_file():
            return []
        return [json.loads(line) for line in self.calls.read_text(encoding="utf-8").splitlines()]

    def argv(self, number):
        return next(c["argv"] for c in self.called() if c["script"] == number)


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def progress(proc):
    """표준 출력의 진행 줄. 진행 줄이 아닌 것이 섞였으면 여기서 걸린다."""
    lines = [json.loads(line) for line in proc.stdout.splitlines()]
    for line in lines:
        assert set(line) <= {"progress", "stage", "done", "total"} and {"progress", "stage"} <= set(line), line
        assert 0 <= line["progress"] <= 1
    values = [line["progress"] for line in lines]
    assert values == sorted(values), "progress 가 줄어들었다"
    return lines


def stages(lines):
    out = []
    for line in lines:
        if not out or out[-1] != line["stage"]:
            out.append(line["stage"])
    return out


def last_line(proc):
    return proc.stderr.strip().splitlines()[-1]


def has(argv, *seq):
    return any(tuple(argv[i:i + len(seq)]) == seq for i in range(len(argv) - len(seq) + 1))


def test_run_writes_result_and_world(repo):
    proc = repo.run()
    assert proc.returncode == 0, proc.stderr
    lines = progress(proc)
    assert lines[0] == {"progress": 0.0, "stage": "prepare"}
    assert lines[-1] == {"progress": 1.0, "stage": "done"}
    assert stages(lines) == ["prepare", "normals", "tiles", "validate", "done"]
    assert [(line["done"], line["total"]) for line in lines if line["stage"] == "tiles" and "total" in line] == [(0, 2), (1, 2)]
    assert sum(line["progress"] == 1.0 for line in lines) == 1   # 1.0 은 다 끝났을 때 한 번만

    r = repo.result()
    assert r["schema"] == "pc2mesh_result/v1" and r["ok"] is True and r["error"] is None and r["warnings"] == []
    assert [(s["id"], s["state"]) for s in r["stages"]] == [("prepare", "done"), ("normals", "done"), ("tiles", "done"), ("validate", "done")]
    data = repo.input.read_bytes()
    assert r["input"] == {"name": "room.ply", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert r["config"] == config.resolve({"schema": config.SCHEMA})   # 기본값까지 채운, 실제로 쓴 설정
    assert r["libraries"]["tangent"]["name"] == "open3d" and r["libraries"]["tangent"]["version"]
    assert r["pc2mesh"]["version"] and r["pc2mesh"]["commit"] == ""    # 임시 폴더는 git 저장소가 아니다
    assert r["world"] == {"dir": "world", "name": "room_world", "tiles": 2, "objects": 0}
    metrics = {s["id"]: s["metrics"] for s in r["stages"]}
    assert metrics["prepare"]["points"] == 800 and metrics["prepare"]["voxel"] == 0.02
    assert metrics["normals"] == {"visibility": "cpu", "radius": None, "points": 10, "unseen_ratio": 0.1, "disagree_ratio": 0.2}
    assert metrics["tiles"] == {"tiles": 2, "visual_triangles": 4, "collision_triangles": 4, "seams": 1, "seam_touch_min": 0.99}
    assert metrics["validate"]["errors"] == 0 and metrics["validate"]["models"] == 2
    assert [item["id"] for item in r["stages"][2]["items"]] == ["f1_struct_x0y0", "f1_struct_x1y0"]

    assert sorted(p.name for p in repo.out.iterdir()) == ["result.json", "world"]
    assert sorted(p.name for p in (repo.out / "world").iterdir()) == ["README.txt", "models", "tiles.json", "world.sdf"]
    assert (repo.work / "data" / "room" / "normals.ply").is_file()        # 중간 결과는 작업 폴더에
    assert not (repo.work / "data" / "room" / "tiles").exists()           # 월드 묶음은 결과 폴더로 옮긴다
    assert not (repo.path / "data").exists()                              # 저장소에는 쓰지 않는다
    assert not list(repo.path.rglob("__pycache__"))
    assert "끝: 월드 room_world, 타일 2개" in last_line(proc)


def test_scripts_run_in_order_with_default_arguments(repo):
    assert repo.run().returncode == 0
    assert [c["script"] for c in repo.called()] == ["31", "32", "38"]
    assert all(c["cwd"] == str(repo.path) for c in repo.called())
    assert repo.argv("31") == [str(repo.input), "--name", "room", "--no-view", "--voxel", "0.02", "--up=z", "--scale", "1.0"]
    assert repo.argv("32") == ["room", "--no-view", "--sensor-height", "2.0", "--scene", "auto", "--final", "auto"]
    assert repo.argv("38") == ["room", "--gz", "fortress", "--tile-size", "15.0", "--overlap", "1.0", "--texture-px", "4096",
                               "--density-quantile", "0.05", "--tile-workers", "1"]


def test_tiles_built_at_once_count_up_as_they_finish(repo):
    """run.tile_workers 가 38번에 가고, 동시에 만들 때는 끝난 타일 수로 진행을 센다."""
    proc = repo.run(repo.config(tiles={"grid": "3x1"}, run={"tile_workers": 2}))
    assert proc.returncode == 0, proc.stderr
    assert has(repo.argv("38"), "--tile-workers", "2")
    lines = [line for line in progress(proc) if line["stage"] == "tiles" and "total" in line]
    assert [(line["done"], line["total"]) for line in lines] == [(0, 3), (1, 3), (2, 3), (3, 3)]
    r = repo.result()
    assert r["config"]["run"] == {"tile_workers": 2} and r["world"]["tiles"] == 3


def test_scripts_get_config_values(repo):
    cfg = repo.config(prepare={"voxel": 0.05, "up": "-y", "scale": 0.001}, normals={"sensor_height": 1.5, "final": "virtual", "radius": 0.08},
                      segment={"gap": 0.2}, objects={"enabled": True, "method": "geometry", "min_points": 100},
                      tiles={"grid": "3x1", "tile_size": 10, "depth": 9, "floor_patch": False, "wall_skirt": False, "floor_support": True,
                             "texture_px": 2048, "visual_total": 900000, "collision_total": 90000},
                      world={"gazebo": "harmonic"})
    proc = repo.run(cfg)
    assert proc.returncode == 0, proc.stderr
    assert [c["script"] for c in repo.called()] == ["31", "32", "42", "43", "38"]
    assert stages(progress(proc)) == ["prepare", "normals", "segment", "objects", "tiles", "validate", "done"]
    a31, a32, a38 = repo.argv("31"), repo.argv("32"), repo.argv("38")
    assert has(a31, "--voxel", "0.05") and "--up=-y" in a31 and has(a31, "--scale", "0.001")
    assert has(a32, "--sensor-height", "1.5") and has(a32, "--final", "virtual") and has(a32, "--radius", "0.08")
    assert repo.argv("42") == ["room", "--gap", "0.2"]
    assert repo.argv("43") == ["room", "--min-points", "100"]
    for seq in (("--gz", "harmonic"), ("--grid", "3x1"), ("--tile-size", "10.0"), ("--depth", "9"), ("--texture-px", "2048"),
                ("--visual-total", "900000"), ("--collision-total", "90000"), ("--density-quantile", "0.01"),
                ("--with-objects",), ("--no-floor-patch",), ("--no-wall-skirt",), ("--floor-support",)):
        assert has(a38, *seq), seq
    r = repo.result()
    assert r["world"] == {"dir": "world", "name": "room_world", "tiles": 3, "objects": 2}
    assert r["stages"][2]["metrics"] == {"method": "geometry", "candidates": 2}
    assert r["stages"][3]["metrics"]["models"] == 2 and [i["id"] for i in r["stages"][3]["items"]] == ["f1_obj_000", "f1_obj_001"]
    assert (repo.out / "world" / "objects.json").is_file()
    lines = [line for line in progress(proc) if line["stage"] == "objects" and "total" in line]
    assert [(line["done"], line["total"]) for line in lines] == [(0, 2), (1, 2), (2, 2)]


def test_scan_texture_color_reaches_every_script_that_needs_it(repo):
    """tiles.texture_color 하나로 31번 (색 점군 저장), 43번, 38번이 같이 켜진다."""
    objects = {"enabled": True, "method": "geometry"}
    proc = repo.run(repo.config(objects=objects, tiles={"texture_color": "scan"}))
    assert proc.returncode == 0, proc.stderr
    assert "--color-cloud" in repo.argv("31")
    assert has(repo.argv("43"), "--texture-color", "scan") and has(repo.argv("38"), "--texture-color", "scan")


@pytest.mark.parametrize("fill", [False, True])
def test_fill_visual_reaches_tiles_and_objects(repo, fill):
    """tiles.fill_visual 하나로 43번과 38번이 같이 켜지고, 기본은 둘 다 꺼져 있다."""
    tiles = {"fill_visual": True} if fill else {}
    proc = repo.run(repo.config(objects={"enabled": True, "method": "geometry"}, tiles=tiles))
    assert proc.returncode == 0, proc.stderr
    assert [("--fill-visual" in repo.argv(n)) for n in ("43", "38")] == [fill, fill]


def test_reflection_reaches_only_the_object_models(repo):
    """objects.reflection 은 43번에만 간다."""
    settings = dict(objects={"enabled": True, "method": "geometry", "reflection": True}, world={"gazebo": "harmonic"})
    proc = repo.run(repo.config(**settings))
    assert proc.returncode == 0, proc.stderr
    assert "--reflection" in repo.argv("43") and "--reflection" not in repo.argv("38")


def test_reflection_is_off_without_objects(repo):
    """플랫폼은 공통 설정에 작업마다 objects.enabled 만 덮어쓴다. 반사를 켜 둔 설정으로 물체를 안 나누는 작업도 돌아야 한다 (색이 없어도)."""
    proc = repo.run(repo.config(objects={"enabled": False, "reflection": True}, world={"gazebo": "harmonic"}), env={"FAKE_COLORS": "0"})
    assert proc.returncode == 0, proc.stderr
    assert [c["script"] for c in repo.called()] == ["31", "32", "38"]
    assert repo.result()["config"]["objects"]["reflection"] is False


def test_reflection_needs_colors(repo):
    settings = dict(objects={"enabled": True, "method": "geometry", "reflection": True}, world={"gazebo": "harmonic"})
    proc = repo.run(repo.config(**settings), env={"FAKE_COLORS": "0"})
    assert proc.returncode == 1
    assert repo.result()["error"]["code"] == "prepare.no_colors" and [c["script"] for c in repo.called()] == ["31"]


def test_input_name_becomes_a_safe_folder_name(repo):
    """38번이 월드 이름을 data 폴더 이름으로 짓는다. 파일 이름에서 영문·숫자·밑줄만 남긴다."""
    odd = repo.input.with_name("3층 사무실 (최종).ply")
    shutil.copy(repo.input, odd)
    assert repo.run(input=odd).returncode == 0
    assert has(repo.argv("31"), "--name", "scan_3")
    assert repo.result()["input"]["name"] == odd.name
    assert 'world name="scan_3_world"' in (repo.out / "world" / "world.sdf").read_text(encoding="utf-8")


def test_failed_script_ends_with_1(repo):
    proc = repo.run(env={"FAKE_FAIL": "32"})
    assert proc.returncode == 1
    assert stages(progress(proc)) == ["prepare", "normals"]            # 1.0 은 나오지 않는다
    r = repo.result()
    assert r["ok"] is False and r["world"] is None
    assert r["error"]["stage"] == "normals" and r["error"]["code"] == "normals.exit"
    assert "32_clean_normals.py 이 3 로 끝났다: 32번이 일부러 실패했다" == r["error"]["message"]
    assert [(s["id"], s["state"]) for s in r["stages"]] == [("prepare", "done"), ("normals", "failed")]
    assert last_line(proc) == r["error"]["message"]                    # 사유는 표준 오류의 마지막 줄에도
    assert [c["script"] for c in repo.called()] == ["31", "32"]
    assert sorted(p.name for p in repo.out.iterdir()) == ["result.json"]


def test_bundle_over_budget_is_a_warning(repo):
    """예산을 넘어도 쓸 수 있는 묶음이면 기본은 경고다. 수치와 정책이 결과에 남는다."""
    proc = repo.run(env={"FAKE_COLLISION": "100001"})
    assert proc.returncode == 0, proc.stderr
    r = repo.result()
    assert r["ok"] is True and [(w["code"], w["stage"]) for w in r["warnings"]] == [("validate.budget_collision", "validate")]
    assert "100,001" in r["warnings"][0]["message"] and r["config"]["validation"] == {"budget": "warn"}
    m = r["stages"][-1]["metrics"]
    assert (m["budget"], m["errors"], m["warnings"]) == ("warn", 0, 1) and r["stages"][-1]["items"][0]["severity"] == "warning"


def test_bundle_over_budget_fails_when_strict(repo):
    """validation.budget 이 error 면 마지막 검사에서 실패한다. 묶음은 결과 폴더에 남아서 들여다볼 수 있다."""
    proc = repo.run(repo.config(validation={"budget": "error"}), env={"FAKE_COLLISION": "100001"})
    assert proc.returncode == 1
    r = repo.result()
    assert r["error"]["stage"] == "validate" and r["error"]["code"] == "validate.budget_collision"
    assert "100,001" in r["error"]["message"] and last_line(proc) == r["error"]["message"]
    last = r["stages"][-1]
    assert (last["id"], last["state"]) == ("validate", "failed") and last["metrics"]["errors"] == 1
    assert last["items"] == [{"id": "budget.collision", "severity": "error", "model": "f1_struct_x0y0",
                              "message": "모델 f1_struct_x0y0: 충돌용 삼각형 100,001개 (예산 100,000)"}]
    assert r["world"] is None and (repo.out / "world" / "world.sdf").is_file()


def test_unexpected_error_still_leaves_a_result(repo):
    """스크립트 결과가 껍데기가 모르는 모양이어도 result.json 과 끝나는 값 1 은 남는다."""
    proc = repo.run(env={"FAKE_BAD_REPORT": "1"})
    assert proc.returncode == 1
    r = repo.result()
    assert r["ok"] is False and r["error"]["stage"] == "tiles" and r["error"]["code"] == "tiles.internal"
    assert "KeyError" in r["error"]["message"] and last_line(proc) == r["error"]["message"]
    assert (r["stages"][-1]["id"], r["stages"][-1]["state"]) == ("tiles", "failed")
    assert "Traceback" in proc.stderr


def test_output_is_utf8_whatever_the_locale(repo):
    """부르는 쪽의 로캘이 C 여도 표준 오류의 글은 UTF-8 이다."""
    env = {k: v for k, v in repo.env().items() if k not in ("PYTHONIOENCODING", "LANG", "LC_CTYPE")}
    env.update(LC_ALL="C", PYTHONCOERCECLOCALE="0", PYTHONUTF8="0")
    proc = subprocess.run(repo.command(*repo.run_args(repo.config(tiles={"tile_size": -1}))), cwd=repo.path, env=env, capture_output=True, timeout=120)
    assert proc.returncode == 2
    assert "0 보다 큰 수여야 한다" in proc.stderr.decode("utf-8")
    assert "0 보다 큰 수여야 한다" in repo.result()["error"]["message"]


def start_failure(repo, proc, code, needle):
    assert proc.returncode == 2, proc.stderr
    assert proc.stdout == "" and repo.called() == []    # 진행 줄도, 스크립트도 없다
    r = repo.result()
    assert r["ok"] is False and r["stages"] == [] and r["error"]["stage"] == "check" and r["error"]["code"] == code
    assert needle in r["error"]["message"] and last_line(proc) == r["error"]["message"]


def test_bad_config_ends_with_2(repo):
    start_failure(repo, repo.run(repo.config(tiles={"tile_size": -1})), "check.config", "tiles.tile_size")


def test_config_that_is_not_json_ends_with_2(repo):
    path = repo.tmp / "broken.json"
    path.write_text("{", encoding="utf-8")
    start_failure(repo, repo.run(path), "check.config", "JSON")
    assert repo.result()["config"] is None


def test_missing_input_ends_with_2(repo):
    start_failure(repo, repo.run(input=repo.tmp / "nope.ply"), "check.input", "점군 파일이 없다")


def test_unknown_input_format_ends_with_2(repo):
    other = repo.input.with_suffix(".obj")
    shutil.copy(repo.input, other)
    start_failure(repo, repo.run(input=other), "check.input", ".e57")


def test_missing_script_ends_with_2(repo):
    (repo.path / "38_tiles.py").unlink()
    start_failure(repo, repo.run(), "check.scripts", "38_tiles.py")


def test_missing_gpu_python_ends_with_2(repo):
    start_failure(repo, repo.run(repo.config(gpu={"python": str(repo.tmp / "no-python")})), "check.gpu_python", "gpu.python")


def test_sam3_that_cannot_run_ends_with_2(repo):
    """물체 분리가 SAM 3 이면 시작할 때 GPU 파이썬에서 torch·SAM 3·가중치를 확인한다."""
    cfg = repo.config(objects={"enabled": True}, gpu={"python": repo.gpu_python})
    start_failure(repo, repo.run(cfg, env={"FAKE_PROBE_EXIT": "1"}), "check.gpu_python", "gpu.python")


def test_nonempty_out_is_left_alone(repo):
    """결과 폴더가 비어 있지 않으면 거기에 아무것도 쓰지 않는다."""
    repo.out.mkdir()
    (repo.out / "keep.txt").write_text("x")
    proc = repo.run()
    assert proc.returncode == 2 and proc.stdout == "" and repo.called() == []
    assert sorted(p.name for p in repo.out.iterdir()) == ["keep.txt"]
    assert "결과 폴더가 비어 있지 않다" in last_line(proc)


def test_out_must_differ_from_work(repo):
    proc = repo.run(out=repo.work)
    assert proc.returncode == 2 and "겹친다" in last_line(proc) and repo.called() == [] and not repo.work.exists()


@pytest.mark.parametrize("where", ["work", "out", "work-in-out", "out-in-work"])
def test_folders_must_not_overlap(repo, where):
    """입력·작업·결과 폴더가 겹치면 아무것도 쓰거나 지우지 않고 끝난다."""
    if where == "work-in-out":
        proc = repo.run(work=repo.out / "work")
    elif where == "out-in-work":
        proc = repo.run(out=repo.work / "out")
    else:
        inside = getattr(repo, where) / "data" / "room" / "room.ply"
        inside.parent.mkdir(parents=True)
        inside.write_bytes(b"scan")
        proc = repo.run(input=inside)
        assert inside.read_bytes() == b"scan"
    assert proc.returncode == 2 and proc.stdout == "" and repo.called() == [], proc.stderr


def test_input_inside_a_used_work_folder_is_not_deleted(repo):
    """앞선 run 이 쓰던 작업 폴더에 둔 입력도 지우지 않는다. 밖에서 안을 가리키는 링크로 줘도 같다."""
    assert repo.run().returncode == 0
    repo.calls.unlink()
    inside = repo.work / "data" / "room" / "room.ply"
    inside.write_bytes(b"scan")
    link = repo.input.with_name("link.ply")
    link.symlink_to(inside)
    for i, path in enumerate((inside, link)):
        out = repo.tmp / f"in{i}"
        assert repo.run(input=path, out=out).returncode == 2
        assert repo.result(out)["error"]["code"] == "check.input" and "작업 폴더 안에 있다" in repo.result(out)["error"]["message"]
    assert inside.read_bytes() == b"scan" and repo.called() == []


def test_work_folder_of_someone_else_is_left_alone(repo):
    """run 이 쓰던 폴더가 아니면 (예: pc2mesh 저장소) 안의 data/<이름> 을 지우지 않는다."""
    raw = repo.work / "data" / "room" / "raw.e57"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"raw")
    start_failure(repo, repo.run(), "check.work", "비어 있지 않")
    assert raw.read_bytes() == b"raw" and sorted(p.name for p in repo.work.iterdir()) == ["data"]


def test_linked_data_folder_is_not_followed(repo):
    assert repo.run().returncode == 0
    repo.calls.unlink()
    other = repo.tmp / "other"
    (other / "room").mkdir(parents=True)
    (other / "room" / "raw.e57").write_bytes(b"raw")
    shutil.rmtree(repo.work / "data")
    (repo.work / "data").symlink_to(other)
    proc = repo.run(out=repo.tmp / "out2")
    assert proc.returncode == 2 and "링크" in last_line(proc)
    assert (other / "room" / "raw.e57").read_bytes() == b"raw"


def test_relative_paths(repo):
    """상대 경로는 부른 자리에서 푼다. 스크립트는 저장소에서 돈다."""
    shutil.copy(repo.input, repo.path / "room.ply")
    proc = repo.run(input="room.ply", work="../work", out="../out")
    assert proc.returncode == 0, proc.stderr
    assert repo.argv("31")[0] == str(repo.path / "room.ply") and (repo.work / "data" / "room").is_dir()


def wait_for(ready, seconds=60):
    deadline = time.time() + seconds
    while not ready() and time.time() < deadline:
        time.sleep(0.05)
    assert ready()


def test_only_one_of_many_runs_gets_the_work_folder(repo):
    """같은 작업 폴더로 동시에 시작해도 하나만 돈다."""
    cfg = repo.config()
    procs = [subprocess.Popen(repo.command(*repo.run_args(cfg, out=repo.tmp / f"o{i}")), cwd=repo.path, env=repo.env({"FAKE_SLEEP": "31"}),
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) for i in range(5)]
    try:
        wait_for(lambda: sum(p.poll() is not None for p in procs) == 4 and repo.pids.is_file())
        assert sorted(p.returncode for p in procs if p.poll() is not None) == [2] * 4
        assert len(repo.called()) == 1
    finally:
        for p in procs:
            p.terminate()
        errs = [p.communicate(timeout=30)[1] for p in procs]
    assert sum("작업 폴더" in e.strip().splitlines()[-1] for e in errs) == 4


@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="/proc 이 있는 OS 에서만 본다")
def test_lock_outlives_a_killed_run_while_its_script_writes(repo):
    """run 만 강제로 죽고 스크립트가 남아 쓰고 있으면 잠겨 있다. 스크립트까지 끝나면 풀린다."""
    p = subprocess.Popen(repo.command(*repo.run_args()), cwd=repo.path, env=repo.env({"FAKE_SLEEP": "32"}),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_for(lambda: repo.pids.is_file() and repo.pids.stat().st_size > 0)
    (pid,) = json.loads(repo.pids.read_text())
    try:
        p.kill()
        p.wait()
        busy = repo.run(out=repo.tmp / "out2")
        assert busy.returncode == 2 and "다른 run" in last_line(busy)
    finally:
        os.kill(pid, signal.SIGKILL)
    wait_for(lambda: not running(pid), 10)
    assert repo.run(out=repo.tmp / "out3").returncode == 0


@pytest.mark.parametrize("fail, code", [(None, 1), ("32", 1)])
def test_result_that_cannot_be_written_is_not_success(repo, fail, code):
    """result.json 을 못 쓰면 0 으로 끝나지 않고 1.0 도 내지 않는다. 이미 실패한 run 은 원래 사유가 마지막 줄이다."""
    proc = repo.run(env={"FAKE_BLOCK": str(repo.out / "result.json" / "x"), **({"FAKE_FAIL": fail} if fail else {})})
    assert proc.returncode == code
    assert all(line["progress"] < 1.0 for line in progress(proc))
    assert "result.json 을 쓰지 못했다" in proc.stderr
    assert ("32번이 일부러 실패했다" if fail else "result.json 을 쓰지 못했다") in last_line(proc)


def world_name_in(out):
    return re.findall(r'<world name="([^"]*)"', (out / "world" / "world.sdf").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name, folder", [("patrol_12ab_world", "patrol_12ab"), ("factory", "factory"), ("_world", None), ("3층", None), ("a b", None), ("", None)])
def test_world_name(repo, name, folder):
    """--world-name 은 world.sdf 의 이름 그대로다. 입력 파일 이름과 상관없다."""
    proc = repo.cli(*repo.run_args(), "--world-name", name)
    if folder is None:
        start_failure(repo, proc, "check.world_name", "월드 이름")
        return
    assert proc.returncode == 0, proc.stderr
    assert world_name_in(repo.out) == [name] and repo.result()["world"]["name"] == name
    assert has(repo.argv("31"), "--name", folder) and repo.result()["input"]["name"] == "room.ply"


def test_rerun_in_the_same_work_folder_starts_clean(repo):
    """같은 작업 폴더에서 다시 돌리면 앞선 중간 결과가 섞이지 않는다."""
    assert repo.run().returncode == 0
    stale = repo.work / "data" / "room" / "stale.txt"
    stale.write_text("x")
    assert repo.run(out=repo.tmp / "out2").returncode == 0
    assert not stale.exists()


def test_gpu_python_comes_from_the_config_only(repo):
    """run 은 PC2MESH_GPU_PYTHON 환경 변수를 읽지 않는다. 설정에 없으면 32번은 CPU 로 돈다."""
    proc = repo.run(env={"PC2MESH_GPU_PYTHON": repo.gpu_python})
    assert proc.returncode == 0, proc.stderr
    assert [c["gpu_env"] for c in repo.called()] == [None, None, None]
    assert repo.result()["stages"][1]["metrics"]["visibility"] == "cpu"


def test_gpu_python_reaches_only_the_normals_script(repo):
    proc = repo.run(repo.config(gpu={"python": repo.gpu_python}))
    assert proc.returncode == 0, proc.stderr
    assert {c["script"]: c["gpu_env"] for c in repo.called()} == {"31": None, "32": repo.gpu_python, "38": None}
    r = repo.result()
    assert r["stages"][1]["metrics"]["visibility"] == "gpu" and r["warnings"] == []


def test_gpu_fallback_is_a_warning(repo):
    proc = repo.run(repo.config(gpu={"python": repo.gpu_python}), env={"FAKE_GPU_FALLBACK": "1"})
    assert proc.returncode == 0, proc.stderr
    r = repo.result()
    assert [(w["code"], w["stage"]) for w in r["warnings"]] == [("normals.gpu_fallback", "normals")]
    assert "CPU로 한다" in r["warnings"][0]["message"] and r["stages"][1]["metrics"]["visibility"] == "cpu"


def test_sam3_runs_with_the_gpu_python(repo):
    proc = repo.run(repo.config(objects={"enabled": True}, gpu={"python": repo.gpu_python}))
    assert proc.returncode == 0, proc.stderr
    assert [c["script"] for c in repo.called()] == ["31", "32", "42sam3", "43", "38"]
    assert repo.argv("42sam3") == [str(repo.work / "data" / "room"), "--cam-spacing", "2.0", "--max-views", "400", "--cam-height", "1.4",
                                   "--min-views", "2", "--min-coverage", "0.3"]
    lines = [line for line in progress(proc) if line["stage"] == "segment" and "total" in line]
    assert [(line["done"], line["total"]) for line in lines] == [(1, 3), (2, 3), (3, 3)]
    assert repo.result()["stages"][2]["metrics"] == {"method": "sam3", "candidates": 2, "views": 3}


def test_sam3_needs_colors(repo):
    """색이 없는 점군은 SAM 3 에 넣을 수 없다. 법선 단계를 돌기 전에 알린다."""
    proc = repo.run(repo.config(objects={"enabled": True}, gpu={"python": repo.gpu_python}), env={"FAKE_COLORS": "0"})
    assert proc.returncode == 1
    r = repo.result()
    assert r["error"]["code"] == "prepare.no_colors" and [c["script"] for c in repo.called()] == ["31"]
    assert r["stages"][0]["metrics"]["has_colors"] is False


def test_no_objects_is_a_warning(repo):
    proc = repo.run(repo.config(objects={"enabled": True, "method": "geometry"}), env={"FAKE_OBJECTS": "0"})
    assert proc.returncode == 0, proc.stderr
    r = repo.result()
    assert [(w["code"], w["stage"]) for w in r["warnings"]] == [("objects.none", "objects")]
    assert r["world"]["objects"] == 0 and has(repo.argv("38"), "--with-objects")


def test_tile_that_missed_its_target_is_a_warning(repo):
    proc = repo.run(env={"FAKE_VISUAL_FIT": "0"})
    assert proc.returncode == 0, proc.stderr
    assert [(w["code"], w["stage"]) for w in repo.result()["warnings"]] == [("tiles.visual_fit", "tiles")]


def test_floor_gap_between_tiles_is_a_warning(repo):
    proc = repo.run(env={"FAKE_SEAM_GAP": "0.3"})
    assert proc.returncode == 0, proc.stderr
    r = repo.result()
    assert [(w["code"], w["stage"]) for w in r["warnings"]] == [("validate.tiles_seam", "validate")]
    assert r["stages"][-1]["metrics"]["warnings"] == 1


def running(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="/proc 이 있는 OS 에서만 본다")
@pytest.mark.parametrize("number, stage", [("32", "normals"), ("38", "tiles")])
def test_sigterm_stops_the_scripts(repo, number, stage):
    """run 만 SIGTERM 을 받아도, 돌던 스크립트와 그 스크립트가 띄운 프로세스까지 내리고 끝난다."""
    p = subprocess.Popen(repo.command(*repo.run_args()), cwd=repo.path, env=repo.env({"FAKE_SLEEP": number, "FAKE_GRANDCHILD": "1"}),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 60
        while not repo.pids.is_file() and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.2)
        pids = json.loads(repo.pids.read_text())
        assert len(pids) == 2 and all(running(pid) for pid in pids)
        t0 = time.time()
        p.send_signal(signal.SIGTERM)
        out, err = p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 128 + signal.SIGTERM
    assert time.time() - t0 < 10, "플랫폼이 강제로 끝내기 (10초) 전에 끝나야 한다"
    deadline = time.time() + 5
    while any(running(pid) for pid in pids) and time.time() < deadline:
        time.sleep(0.05)
    assert not any(running(pid) for pid in pids), "스크립트나 그 자식이 남았다"
    assert err.strip().splitlines()[-1].startswith("취소됐다")
    assert [json.loads(line)["stage"] for line in out.splitlines()][-1] == stage
    r = repo.result()      # 취소한 작업의 결과는 플랫폼이 읽지 않지만, 남기면 어디서 멈췄는지 보인다
    assert r["ok"] is False and r["error"] == {"stage": stage, "code": "cancelled", "message": "취소됐다"}
    assert (repo.work / "data" / "room").is_dir()                      # 작업 폴더는 그대로 둔다
    assert repo.run(out=repo.tmp / "out2").returncode == 0              # 잠금이 풀려서 같은 작업 폴더로 다시 돌릴 수 있다


@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="/proc 이 있는 OS 에서만 본다")
def test_script_that_ignores_sigterm_is_killed(repo):
    """SIGTERM 을 듣지 않는 스크립트는 8초 뒤 강제로 끝낸다. 그동안 신호가 한 번 더 와도 (워커와 플랫폼 도구가 둘 다 보낸다) 정리를 마친다."""
    p = subprocess.Popen(repo.command(*repo.run_args()), cwd=repo.path, env=repo.env({"FAKE_SLEEP": "32", "FAKE_STUBBORN": "1"}),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 60
        while not repo.pids.is_file() and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)
        (pid,) = json.loads(repo.pids.read_text())
        t0 = time.time()
        p.send_signal(signal.SIGTERM)
        time.sleep(1.0)
        assert p.poll() is None and running(pid)     # 스크립트가 버티는 동안 기다린다
        p.send_signal(signal.SIGTERM)
        _out, err = p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    took = time.time() - t0
    assert p.returncode == 128 + signal.SIGTERM and 7.5 < took < 10, took   # 플랫폼이 강제로 끝내는 10초보다 먼저
    assert not running(pid)
    assert repo.result()["error"]["code"] == "cancelled" and err.strip().splitlines()[-1].startswith("취소됐다")


@pytest.mark.skipif(shutil.which("git") is None, reason="git 이 없다")
def test_result_records_the_commit(repo):
    """result.json 에 pc2mesh 의 커밋이 남는다. run 은 저장소에 아무것도 쓰지 않아서 돌린 뒤에도 깨끗하다."""
    git = lambda *args: subprocess.run(["git", "-C", str(repo.path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],   # noqa: E731
                                       check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    assert repo.run().returncode == 0
    assert repo.result()["pc2mesh"] == {"version": repo.result()["pc2mesh"]["version"], "commit": git("rev-parse", "HEAD"), "dirty": False}
    assert git("status", "--porcelain") == ""
    (repo.path / "38_tiles.py").write_text((repo.path / "38_tiles.py").read_text(encoding="utf-8") + "\n# 고침\n", encoding="utf-8")
    assert repo.run(out=repo.tmp / "out2").returncode == 0
    assert repo.result(repo.tmp / "out2")["pc2mesh"]["dirty"] is True


def test_check_command(repo):
    ok = repo.cli("check", "--config", repo.config(gpu={"python": repo.gpu_python}))
    assert ok.returncode == 0, ok.stderr
    doc = json.loads(ok.stdout)
    assert doc["ok"] is True and doc["config"]["gpu"]["python"] == repo.gpu_python and doc["libraries"]["simplify"]["name"] == "open3d"
    bad = repo.cli("check", "--config", repo.config(tiles={"tile_size": -1}))
    assert bad.returncode == 2 and bad.stdout == "" and "tiles.tile_size" in last_line(bad)
    no_cuda = repo.cli("check", "--config", repo.config(gpu={"python": repo.gpu_python}), env={"FAKE_PROBE_EXIT": "1"})
    assert no_cuda.returncode == 2 and "gpu.python" in last_line(no_cuda)   # check 는 쓰지 않을 수도 있는 GPU 까지 돌려 본다
    assert repo.called() == []


def test_validate_command(repo, tmp_path):
    world = _bundle.write_world(tmp_path / "world", TILES)
    ok = repo.cli("validate", world)
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["ok"] is True and "실패 0건" in last_line(ok)
    (world / "tiles.json").unlink()
    bad = repo.cli("validate", world)
    assert bad.returncode == 1 and json.loads(bad.stdout)["problems"][0]["code"] == "tiles.missing"
    assert "[실패] tiles.missing" in bad.stderr
    assert repo.cli("validate", tmp_path / "nope").returncode == 2
    over = _bundle.write_world(tmp_path / "over", TILES, models={TILES[0][0]: dict(collision_triangles=100_001)})
    assert repo.cli("validate", over).returncode == 0 and repo.cli("validate", over, "--budget", "error").returncode == 1


# ── validate: 규칙마다 ────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def world(tmp_path):
    return _bundle.write_world(tmp_path / "world", TILES, [("f1_obj_000", (1.0, 1.0))])


def codes(result, severity="error"):
    return sorted({p["code"] for p in result["problems"] if p["severity"] == severity})


def edit_tiles(world, change):
    doc = json.loads((world / "tiles.json").read_text(encoding="utf-8"))
    change(doc)
    (world / "tiles.json").write_text(json.dumps(doc), encoding="utf-8")


def test_good_bundle_passes(world):
    r = validate.validate_world(world)
    assert r["ok"] is True and r["problems"] == []
    s = r["stats"]
    assert (s["models"], s["tiles"], s["objects"], s["visual_triangles"], s["collision_triangles"]) == (3, 2, 1, 6, 6)
    assert [(seam["a"], seam["b"], seam["axis"], seam["at"]) for seam in s["seams"]] == [("f1_struct_x0y0", "f1_struct_x1y0", "x", 4.0)]
    assert s["seams"][0]["floor_ratio"] > 0.9


def _include_twice(world):
    sdf = world / "world.sdf"
    block = "    <include>\n      <uri>model://f1_obj_000</uri>\n      <name>f1_obj_000</name>\n    </include>\n"
    sdf.write_text(sdf.read_text(encoding="utf-8").replace("  </world>", block + "  </world>"), encoding="utf-8")


def _png_texture(world):
    from PIL import Image

    Image.new("RGB", (8, 8)).save(world / "models" / "f1_obj_000" / "texture_f1_obj_000.jpg", "PNG")


def _move_tile(world, bounds):
    edit_tiles(world, lambda doc: doc["tiles"][1].update(bounds=list(bounds)))
    _bundle.write_model(world / "models", "f1_struct_x1y0", bounds)


def _face(world, line, mesh="f1_struct_x0y0/collision.obj"):
    with open(world / "models" / mesh, "a") as f:
        f.write(line + "\n")


BROKEN = {   # 이름 → (묶음을 깨는 법, 나와야 하는 실패 코드)
    "world.sdf 가 XML 이 아니다": (lambda w: (w / "world.sdf").write_text("<sdf>"), ["world.unreadable"]),
    "include 한 모델 폴더가 없다": (lambda w: shutil.rmtree(w / "models" / "f1_obj_000"), ["world.model_missing"]),
    "include 이름이 겹친다": (_include_twice, ["world.include"]),
    "tiles.json 이 없다": (lambda w: (w / "tiles.json").unlink(), ["tiles.missing"]),
    "tiles.json 에 정하지 않은 필드가 있다": (lambda w: edit_tiles(w, lambda d: d["tiles"][0].update(visual_triangles=2)), ["tiles.invalid"]),
    "tiles.json 의 schema 가 다르다": (lambda w: edit_tiles(w, lambda d: d.update(schema="world_tiles/v2")), ["tiles.invalid"]),
    "bounds 가 뒤집혔다": (lambda w: edit_tiles(w, lambda d: d["tiles"][0].update(bounds=[4, 0, 0, 4])), ["tiles.invalid"]),
    "타일이 월드에 배치되지 않았다": (lambda w: edit_tiles(w, lambda d: d["tiles"].append(
        dict(model="f1_struct_x2y0", level="1F", bounds=[8, 0, 12, 4]))), ["tiles.placement"]),
    "충돌 메시가 없다": (lambda w: (w / "models" / "f1_struct_x0y0" / "collision.obj").unlink(), ["model.file_missing"]),
    "model.config 가 없다": (lambda w: (w / "models" / "f1_obj_000" / "model.config").unlink(), ["model.file_missing"]),
    "텍스처 파일이 없다": (lambda w: (w / "models" / "f1_obj_000" / "texture_f1_obj_000.jpg").unlink(), ["model.file_missing", "model.texture"]),
    "충돌 OBJ 에 법선이 없다": (lambda w: _bundle.write_model(w / "models", "f1_struct_x0y0", TILES[0][1], collision_normals=False),
                         ["model.collision_normals"]),
    "텍스처가 JPEG 가 아니다": (_png_texture, ["model.texture"]),
    "보기용 삼각형이 예산을 넘는다": (lambda w: _bundle.write_model(w / "models", "f1_obj_000", (-0.2, -0.2, 0.2, 0.2), z=0.5,
                                                         visual_triangles=1_000_001), ["budget.visual"]),
    "충돌용 삼각형이 예산을 넘는다": (lambda w: _bundle.write_model(w / "models", "f1_struct_x0y0", TILES[0][1], collision_triangles=100_001),
                           ["budget.collision"]),
    "텍스처가 예산보다 크다": (lambda w: _bundle.write_model(w / "models", "f1_obj_000", (-0.2, -0.2, 0.2, 0.2), z=0.5, texture=(8200, 8)),
                      ["budget.texture"]),
    "메시가 타일 경계를 넘는다": (lambda w: _bundle.write_model(w / "models", "f1_struct_x1y0", (4.0, 0.0, 8.2, 4.0)), ["tiles.extent"]),
    "면이 없는 꼭짓점을 가리킨다": (lambda w: _face(w, "f 1//1 2//1 9//1"), ["model.mesh"]),
    "면이 0번 꼭짓점을 가리킨다": (lambda w: _face(w, "f 0//1 1//1 2//1"), ["model.mesh"]),
    "면이 없는 법선을 가리킨다": (lambda w: _face(w, "f 1//1 2//2 3//7"), ["model.mesh"]),
    "면의 꼭짓점이 둘뿐이다": (lambda w: _face(w, "f 1//1 2//1"), ["model.mesh"]),
    "면을 읽을 수 없다": (lambda w: _face(w, "f a//1 b//1 c//1"), ["model.mesh"]),
    "꼭짓점 좌표가 nan 이다": (lambda w: _face(w, "v nan 0 0"), ["model.mesh"]),
    "꼭짓점 좌표를 읽을 수 없다": (lambda w: _face(w, "v 1 2"), ["model.mesh"]),
    "물체 모델의 보기용 면이 깨졌다": (lambda w: _face(w, "f 1/1/1 2/9/1 3/1/1", "f1_obj_000/visual.obj"), ["model.mesh"]),
    "이웃 타일의 경계가 겹친다": (lambda w: _move_tile(w, (3.5, 0.0, 8.0, 4.0)), ["tiles.bounds_overlap"]),
    "이웃 타일의 경계가 벌어졌다": (lambda w: _move_tile(w, (4.2, 0.0, 8.0, 4.0)), ["tiles.bounds_gap"]),
}


@pytest.mark.parametrize("name", list(BROKEN))
def test_broken_bundle_fails(world, name):
    change, expected = BROKEN[name]
    change(world)
    r = validate.validate_world(world, "error")
    assert r["ok"] is False and codes(r) == expected, r["problems"]
    loose = validate.validate_world(world)            # 기본 정책에서는 예산만 경고로 내려간다
    budget = [c for c in expected if c.startswith("budget.")]
    assert codes(loose) == [c for c in expected if c not in budget] and codes(loose, "warning") == budget


def test_budget_edges_pass(world):
    """예산과 딱 같은 수는 지난다 (넘어야 실패)."""
    _bundle.write_model(world / "models", "f1_obj_000", (-0.2, -0.2, 0.2, 0.2), z=0.5, visual_triangles=1_000_000,
                        collision_triangles=100_000, texture=(8192, 8))
    r = validate.validate_world(world, "error")
    assert r["ok"] is True and r["problems"] == [], r["problems"]
    assert r["stats"]["visual_triangles"] == 1_000_004


def test_world_total_budget(world, monkeypatch):
    monkeypatch.setattr(validate, "WORLD_VISUAL_MAX", 5)
    assert codes(validate.validate_world(world, "error")) == ["budget.world"]
    assert codes(validate.validate_world(world), "warning") == ["budget.world"]


def test_mesh_may_cross_the_boundary_a_little(world):
    """타일 메시는 경계를 0.10 m 까지 넘어도 된다 (이웃과 맞물리는 폭)."""
    _bundle.write_model(world / "models", "f1_struct_x1y0", (3.92, 0.0, 8.0, 4.0))
    assert validate.validate_world(world)["ok"] is True


def test_floor_gap_is_only_a_warning(world):
    _bundle.write_model(world / "models", "f1_struct_x1y0", TILES[1][1], visual_bounds=(4.3, 0.0, 8.0, 4.0))
    r = validate.validate_world(world)
    assert r["ok"] is True and codes(r) == [] and codes(r, "warning") == ["tiles.seam"]
    assert r["stats"]["seams"][0]["floor_ratio"] < 0.5


def test_tiles_on_different_levels_are_not_neighbours(world):
    edit_tiles(world, lambda d: d["tiles"][1].update(level="2F", bounds=[3.0, 0.0, 8.0, 4.0]))
    _bundle.write_model(world / "models", "f1_struct_x1y0", (3.0, 0.0, 8.0, 4.0))
    r = validate.validate_world(world)
    assert r["ok"] is True and r["stats"]["seams"] == []


def test_placed_tile_is_checked_where_it_stands(world):
    """타일 include 에 pose 가 있으면 그 자리에서 경계를 본다."""
    sdf = world / "world.sdf"
    text = sdf.read_text(encoding="utf-8")
    old = "      <name>f1_struct_x1y0</name>\n"
    assert old in text
    sdf.write_text(text.replace(old, old + "      <pose>1 0 0 0 0 0</pose>\n"), encoding="utf-8")
    assert codes(validate.validate_world(world)) == ["tiles.extent"]


@pytest.mark.parametrize("save", [{}, {"progressive": True}, {"optimize": True, "quality": 95}], ids=["baseline", "progressive", "optimized"])
def test_jpeg_size(tmp_path, save):
    path = tmp_path / "t.jpg"
    _bundle.jpeg(path, 640, 480, **save)
    assert validate.jpeg_size(path) == (640, 480)


def test_jpeg_size_of_other_files(tmp_path):
    from PIL import Image

    png, cut, empty = tmp_path / "a.jpg", tmp_path / "b.jpg", tmp_path / "c.jpg"
    Image.new("RGB", (8, 8)).save(png, "PNG")
    cut.write_bytes(b"\xff\xd8\xff\xe0\x00")
    empty.write_bytes(b"")
    assert validate.jpeg_size(png) is None and validate.jpeg_size(cut) is None and validate.jpeg_size(empty) is None


def test_read_obj_counts_polygons_as_fans(tmp_path):
    path = tmp_path / "m.obj"
    path.write_text("mtllib a.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 2 0\nvn 0 0 1\nf 1//1 2//1 3//1\nf 1 3 4 5\nf -5 -4 -3\n")
    info = validate.read_obj(path)
    assert info["bad_faces"] == 0 and info["bad_vertices"] == 0
    assert info["triangles"] == 4 and info["normals"] == 1 and info["mtllibs"] == ["a.mtl"]
    assert info["tris"].shape == (4, 3, 3)
    assert info["tris"][3].tolist() == [[0, 0, 0], [1, 0, 0], [1, 1, 0]]   # 음수 번호는 끝에서 센다
