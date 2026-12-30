"""
물체 반사 (43번 --reflection, env_map.py)를 본다. 앞쪽은 환경맵만 (몇 초), 뒤쪽은 가구 있는 합성 방을 진짜로 돌린다.
화면에서 어떻게 보이는지는 여기서 보지 않는다 (Gazebo Harmonic 이 있어야 한다).

실행:
  pytest tests/test_reflection.py
"""
import importlib
import json
import os
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
env_map = importlib.import_module("env_map")
m43 = importlib.import_module("43_object_models")

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
SCRIPT_TIMEOUT_S = 300   # 합성 방에서 스크립트 하나에 주는 시간 [s]
N = env_map.FACE_PX
AXES = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)


def linear(color):
    return np.asarray(color) ** env_map.GAMMA * env_map.BRIGHTNESS


def lookup(image, world):
    """세계 방향 world 에 비치는 색."""
    return image.reshape(-1, 3)[env_map.pixel_index(np.atleast_2d(world) * env_map.LOOKUP, image.shape[1])]


def test_directions_and_pixels_are_inverse():
    d = env_map.face_directions(N).reshape(-1, 3)
    assert np.array_equal(env_map.pixel_index(d, N), np.arange(6 * N * N))


def test_colors_appear_in_the_direction_they_were_scanned():
    """축마다 색이 다른 점을 두면 그 방향에 그 색이 보인다. 위아래가 뒤집히지 않고, 뒤에 가린 점은 안 보인다."""
    center = np.array([3.0, -2.0, 1.0])
    colors = np.linspace(0.1, 0.9, 18).reshape(6, 3)
    behind = np.full((6, 3), 0.5)
    image, _ = env_map.look_around(np.r_[center + 5 * AXES, center + 2 * AXES], np.r_[behind, colors], center)
    assert np.allclose(lookup(image, AXES), linear(colors))


def test_empty_directions_get_the_assumed_light():
    """바닥만 찍힌 방: 옆은 창, 위는 천장, 아래 빈 곳은 바닥 색."""
    image, empty = env_map.look_around(np.array([[0.0, 0.0, -1.0]]), np.array([[0.5, 0.5, 0.5]]), np.zeros(3))
    assert empty > 0.99
    side, up, down = lookup(image, [[1, 0, 0.01], [0, 0.1, 1], [0.5, 0, -1]])
    assert np.allclose(side, env_map.WINDOW * env_map.BRIGHTNESS)
    assert np.allclose(up, env_map.CEILING * env_map.BRIGHTNESS)
    assert np.allclose(down, linear([0.5, 0.5, 0.5]))


def test_gaps_between_points_are_not_windows():
    """벽 한가운데의 한 칸 틈은 벽 색이 되고, 벽 끝 (이웃 절반이 빔)은 빈 채로 남는다."""
    image = np.full((6, N, N, 3), np.nan)
    image[0, 10:20, 10:20] = 0.3
    image[0, 15, 15] = np.nan
    filled = env_map.fill_gaps(image)
    assert np.allclose(filled[0, 15, 15], 0.3)
    image[0, 15, 15] = 0.3
    assert np.array_equal(filled, image, equal_nan=True)


def test_view_point_is_a_free_spot():
    free = np.array([[0.0, 0, 1], [2, 0, 1], [9, 0, 1]])
    assert np.array_equal(env_map.view_point(np.zeros((1, 3)), free), [2, 0, 1])
    assert np.array_equal(env_map.view_point(np.zeros((1, 3)), free[:0]), [0, 0, env_map.VIEW_HEIGHT])


def test_blur_keeps_flat_light_and_spreads_a_bright_spot():
    flat = env_map.blur_levels(np.full((6, N, N, 3), 0.3))
    assert [level.shape[1] for level in flat] == [N >> k for k in range(int(np.log2(N)) + 1)]
    assert all(np.allclose(level, 0.3) for level in flat)
    spot = np.zeros((6, N, N, 3))
    spot[0, N // 2 - 4:N // 2 + 4, N // 2 - 4:N // 2 + 4] = 1.0
    peaks = [level.max() for level in env_map.blur_levels(spot)]
    # 1 px 단계는 뺀다: 픽셀이 빛을 정면으로 봐서, 비껴 보는 2 px 단계보다 조금 밝을 수 있다
    assert all(a > b for a, b in zip(peaks[:-1], peaks[1:-1])) and max(peaks[-2:]) < 0.1


def test_dds_layout():
    """DDS 머리와 크기: 큐브맵 6면, 밉맵 전부, RGBA 반정밀도 실수."""
    levels = env_map.blur_levels(np.full((6, N, N, 3), 0.25))
    data = env_map.dds_bytes(levels)
    height, width = struct.unpack_from("<2I", data, 12)
    assert data[:4] == b"DDS " and (height, width) == (N, N) and struct.unpack_from("<I", data, 28)[0] == len(levels)
    assert struct.unpack_from("<I", data, 84)[0] == env_map.DXGI_RGBA16F and struct.unpack_from("<I", data, 112)[0] == 0xFE00
    pixels = np.frombuffer(data[env_map.DDS_HEADER_BYTES:], "<f2").reshape(-1, 4)
    assert len(pixels) == 6 * sum((N >> k) ** 2 for k in range(len(levels)))
    assert np.allclose(pixels, [0.25, 0.25, 0.25, 1.0], atol=1e-3)


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    """가구 있는 합성 방의 물체 모델을 무광과 반사로 한 번씩. {이름: objects 폴더}, 실행 함수"""
    path = tmp_path_factory.mktemp("reflection")
    for script in ROOT.glob("*.py"):
        shutil.copy(script, path)

    def run(script, *args, code=0):
        p = subprocess.run([sys.executable, script, *args], cwd=path, env=ENV, capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_S)
        assert p.returncode == code, f"{script} 끝난 값 {p.returncode}\n{p.stdout[-2500:]}\n{p.stderr[-2500:]}"
        return p.stdout + p.stderr

    run("21_make_synth_room.py", "--clutter", "--no-view")
    ply = str(path / "data" / "synth_clutter.ply")   # 합성 방에는 색이 없다
    pcd = o3d.io.read_point_cloud(ply)
    pcd.paint_uniform_color((0.6, 0.5, 0.4))
    o3d.io.write_point_cloud(ply, pcd)
    run("31_prepare.py", "data/synth_clutter.ply", "--name", "room", "--no-view")
    run("32_clean_normals.py", "room", "--no-view")
    run("42_objects.py", "room")
    data = path / "data" / "room"
    objects = json.loads((data / "objects.json").read_text())   # 기하 방식에는 종류가 없다. SAM 3 처럼 세 개에 적는다
    chair, table, plant = sorted(objects["objects"], key=lambda o: -o["points"])[:3]
    chair["class"], table["class"], plant["class"] = "chair", "table", "potted plant"
    (data / "objects.json").write_text(json.dumps(objects))
    out = {}
    for name, flags in (("matte", []), ("reflective", ["--reflection"])):
        run("43_object_models.py", "room", *flags)
        out[name] = shutil.copytree(data / "objects", path / name)
    return out, (chair["id"], {table["id"], plant["id"]}), data, run


def test_only_the_material_changes(room):
    """메시, 텍스처, 충돌은 바이트까지 같다. 다른 것은 model.sdf, 목록, 새 env.dds 뿐이다."""
    out, _, _, _ = room
    files = {k: {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()} for k, d in out.items()}
    assert {Path(f).name for f in files["reflective"] - files["matte"]} == {m43.ENV_FILE} and files["matte"] < files["reflective"]
    changed = {Path(f).name for f in files["matte"] if (out["matte"] / f).read_bytes() != (out["reflective"] / f).read_bytes()}
    assert changed == {"model.sdf", "objects.json"}
    assert "material" not in "".join(p.read_text() for p in out["matte"].rglob("model.sdf"))


def test_tables_and_plants_stay_matte(room):
    """책상과 화분은 --reflection 을 줘도 모델 폴더가 바이트까지 무광과 같다."""
    out, (_, matte), _, _ = room
    for k in matte:
        name = f"{m43.OBJ_PREFIX}_{k:03d}"
        a, b = ({p.name: p.read_bytes() for p in (out[side] / "models" / name).iterdir()} for side in ("matte", "reflective"))
        assert a and a == b


def test_models_point_at_their_own_files(room):
    out, (chair, matte), _, _ = room
    rows = json.loads((out["reflective"] / "objects.json").read_text())["objects"]
    assert {r["id"] for r in rows if "roughness" not in r} == matte
    rows = [r for r in rows if r["id"] not in matte]
    assert len(rows) > 2 and {r["roughness"] for r in rows} == {m43.ROUGHNESS["chair"], m43.ROUGHNESS_DEFAULT}
    for row in rows:
        folder = out["reflective"] / "models" / row["name"]
        root = ET.parse(folder / "model.sdf").getroot()
        metal = root.find("model/link/visual/material/pbr/metal")
        assert (folder / metal.findtext("albedo_map")).is_file() and (folder / metal.findtext("environment_map")).is_file()
        assert float(metal.findtext("roughness")) == row["roughness"] and float(metal.findtext("metalness")) == 0
        assert (row["roughness"] == m43.ROUGHNESS["chair"]) == (row["id"] == chair)
        strength = m43.STRENGTH["chair"] if row["id"] == chair else 1.0
        assert root.findtext("model/link/visual/material/specular").split() == [f"{strength:g}"] * 3 + ["1"]
        assert root.find("model/link/collision/material") is None


def test_reflection_without_colors_says_why(room):
    """색이 없는 점군이면 모델을 만들기 전에 멈춘다. (이 시험이 normals.ply 의 색을 지우므로 맨 뒤에 둔다)"""
    _, _, data, run = room
    pcd = o3d.io.read_point_cloud(str(data / "normals.ply"))
    pcd.colors = o3d.utility.Vector3dVector()
    o3d.io.write_point_cloud(str(data / "normals.ply"), pcd)
    assert "색이 없는 점군" in run("43_object_models.py", "room", "--reflection", code=1)
