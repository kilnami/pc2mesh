"""
보기용 메시의 빈 곳 메우기 (38·43번 --fill-visual)를 본다: 바닥 패치와 뒤집은 면.
앞쪽 시험은 34번 함수를 작은 메시로 보고 (몇 초), 뒤쪽 시험은 가구 있는 합성 방을 진짜로 돌린다.

실행:
  pytest tests/test_fill_visual.py
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
m34 = importlib.import_module("34_export")
m38 = importlib.import_module("38_tiles")

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
SCRIPT_TIMEOUT_S = 300          # 합성 방에서 스크립트 하나에 주는 시간 [s]
SIDE, STEP = 3.0, 0.05          # 시험 바닥 한 변과 격자 간격 [m]
HOLE = (1.2, 1.8)               # 바닥 구멍의 x, y 범위 [m]
FLOOR_COLOR, WALL_COLOR = (0.6, 0.4, 0.2), (0.0, 0.0, 1.0)


def grid(n, at, color):
    """n x n 칸 격자 메시. at(i, j) 가 꼭짓점 위치다."""
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"))
    a = np.array([k * (n + 1) + m for k in range(n) for m in range(n)])
    T = np.vstack([np.c_[a, a + n + 1, a + n + 2], np.c_[a, a + n + 2, a + 1]])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(at(i * STEP, j * STEP)), o3d.utility.Vector3iVector(T))
    m.paint_uniform_color(color)
    m.compute_vertex_normals()
    return m


def floor_with_hole():
    """가운데가 뚫린 바닥 + 한쪽 가장자리의 파란 벽, 그리고 구멍에만 점이 없는 점군."""
    n = round(SIDE / STEP)
    floor = grid(n, lambda x, y: np.c_[x, y, np.zeros(len(x))], FLOOR_COLOR)
    center = np.asarray(floor.vertices)[np.asarray(floor.triangles)].mean(axis=1)
    floor.remove_triangles_by_mask(((center[:, :2] > HOLE[0]) & (center[:, :2] < HOLE[1])).all(axis=1))
    floor.remove_unreferenced_vertices()
    floor += grid(n, lambda x, z: np.c_[x, np.zeros(len(x)), z], WALL_COLOR)
    g = np.arange(STEP / 4, SIDE, STEP / 2)
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    seen = ~((x > HOLE[0]) & (x < HOLE[1]) & (y > HOLE[0]) & (y < HOLE[1]))
    return floor, np.c_[x, y, np.zeros(len(x))][seen]


def hits(mesh, origins, direction):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rays = np.c_[origins, np.tile(direction, (len(origins), 1))].astype(np.float32)
    return scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()


def test_floor_patch_covers_the_hole_just_below_the_floor():
    floor, P = floor_with_hole()
    patch, info = m34.visual_floor_patch(floor, P)
    g = np.linspace(HOLE[0] + 0.01, HOLE[1] - 0.01, 30)
    above = np.array([(x, y, 1.0) for x in g for y in g])
    assert info["unseen"] > 0 and not np.isfinite(hits(floor, above, (0, 0, -1))).any()
    assert np.allclose(hits(patch, above, (0, 0, -1)), 1.0 + m34.FILL_DROP, atol=1e-4)


def test_uneven_floor_patch_has_no_cracks():
    """둘레 바닥이 울퉁불퉁해도 패치 안에 벌어진 틈이 없다. 틈은 비스듬히 봐야 보이므로 낮은 광선으로 훑는다."""
    floor, P = floor_with_hole()
    V = np.asarray(floor.vertices)
    ground = V[:, 2] == 0
    V[ground, 2] = 0.03 * np.sin(9 * V[ground, 0]) * np.cos(7 * V[ground, 1])
    patch, _ = m34.visual_floor_patch(floor, P)
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    g = np.linspace(HOLE[0] + 0.05, HOLE[1] - 0.05, 60)
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    merged = floor + patch
    for a in angle:
        d = np.array([np.cos(a), np.sin(a), -0.15])                            # 약 9도 아래로
        origins = np.c_[x, y, np.zeros(len(x))] - d * 0.6
        assert np.isfinite(hits(merged, origins, d)).all(), f"{np.degrees(a):.0f}도에서 틈이 보인다"


def test_floor_patch_takes_the_color_of_the_floor_not_the_wall():
    floor, P = floor_with_hole()
    patch, _ = m34.visual_floor_patch(floor, P)
    assert np.allclose(np.asarray(patch.vertex_colors), FLOOR_COLOR, atol=1e-6)
    near_wall = o3d.geometry.TriangleMesh(patch).translate((0, -HOLE[0], 0))    # 벽 바로 앞이어도 벽 색이 묻지 않는다
    assert np.allclose(np.asarray(m34.color_floor_patch(near_wall, floor).vertex_colors), FLOOR_COLOR, atol=1e-6)


def test_a_whole_floor_gets_no_patch():
    n = round(SIDE / STEP)
    floor = grid(n, lambda x, y: np.c_[x, y, np.zeros(len(x))], FLOOR_COLOR)
    g = np.arange(STEP / 4, SIDE, STEP / 2)
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    assert m34.visual_floor_patch(floor, np.c_[x, y, np.zeros(len(x))])[0] is None


def test_back_faces_mirror_the_front_with_the_same_texture():
    front = m34.bake_texture(grid(2, lambda x, y: np.c_[x, y, np.zeros(len(x))], FLOOR_COLOR))[0]
    both = m34.add_back_faces(front)
    n = len(front.triangles)
    V, T, N = (np.asarray(a) for a in (both.vertices, both.triangles, both.vertex_normals))
    uv, uv0 = np.asarray(both.triangle_uvs).reshape(-1, 3, 2), np.asarray(front.triangle_uvs).reshape(-1, 3, 2)
    assert len(T) == 2 * n
    face = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    assert (face[:n, 2] > 0).all() and (face[n:, 2] < 0).all()
    assert (np.einsum("tc,tkc->tk", face, N[T]) > 0).all()                    # 꼭짓점 법선도 면과 같은 쪽
    assert np.array_equal(uv[:n], uv0)
    for k, other in enumerate((0, 2, 1)):                                      # 같은 자리의 꼭짓점은 같은 UV
        assert np.array_equal(V[T[n:, k]], V[T[:n, other]]) and np.array_equal(uv[n:, k], uv0[:, other])
    assert np.array_equal(np.asarray(both.textures[0]), np.asarray(front.textures[0]))


def test_doubled_tile_stays_inside_the_triangle_budget():
    assert 2 * m38.FILL_VISUAL_MAX < m38.VISUAL_MAX


def test_filled_tile_keeps_the_texture_cell_size():
    """원본 점 색일 때 바닥 패치를 더해도 삼각형마다 받는 텍스처 칸이 줄지 않게, 칸 수의 경계 (512 x 512) 아래에 3만 개 넘는 자리가 있다."""
    slots = 512 ** 2
    assert m38.SCAN_VISUAL_MIN <= slots and m38.FILL_SCAN_MIN + 30_000 < slots


# ── 합성 방을 진짜로 ───────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def room(tmp_path_factory):
    """가구 있는 합성 방을 끄고, 켜고 한 번씩. {"off", "on": 작업 폴더}"""
    first = tmp_path_factory.mktemp("fill_off")
    for script in ROOT.glob("*.py"):
        shutil.copy(script, first)

    def run(path, script, *args):
        p = subprocess.run([sys.executable, script, *args], cwd=path, env=ENV, capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_S)
        assert p.returncode == 0, f"{script} 끝난 값 {p.returncode}\n{p.stdout[-2500:]}\n{p.stderr[-2500:]}"

    run(first, "21_make_synth_room.py", "--clutter", "--no-view")
    run(first, "31_prepare.py", "data/synth_clutter.ply", "--name", "room", "--no-view")
    run(first, "32_clean_normals.py", "room", "--no-view")
    run(first, "42_objects.py", "room")
    second = tmp_path_factory.mktemp("fill_on") / "work"
    shutil.copytree(first, second)

    def build(path, *fill):
        run(path, "43_object_models.py", "room", *fill)
        run(path, "38_tiles.py", "room", "--grid", "2x1", "--with-objects", "--tile-workers", "2", *fill)
    with ThreadPoolExecutor(2) as pool:
        for job in (pool.submit(build, first), pool.submit(build, second, "--fill-visual")):
            job.result()
    return dict(off=first / "data" / "room", on=second / "data" / "room")


def test_collision_and_layout_do_not_change(room):
    """충돌용 메시와 월드 배치는 켜든 끄든 바이트까지 같다."""
    tiles = {k: d / "tiles" for k, d in room.items()}
    files = {k: sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()) for k, d in tiles.items()}
    assert files["off"] == files["on"]
    same = [f for f in files["on"] if not Path(f).name.startswith(("visual.obj", "texture", "objects.json"))]
    assert sum(f.endswith("collision.obj") for f in same) > 2, "타일 2개와 물체가 있어야 한다"
    assert not [f for f in same if (tiles["off"] / f).read_bytes() != (tiles["on"] / f).read_bytes()]


def test_reports_count_the_triangles_in_the_files(room):
    count = lambda p: sum(line.startswith("f ") for line in p.open())
    for d in room.values():
        rows = json.loads((d / "tiles_report.json").read_text())["tiles"] + json.loads((d / "objects" / "objects.json").read_text())["objects"]
        for r in rows:
            assert count(d / "tiles" / "models" / r["name"] / "visual.obj") == r["visual_triangles"], r["name"]


def test_visual_floor_has_no_holes_when_filled(room):
    """바닥 점이 있는 칸에서 보기용 메시가 비는 비율이 줄어 0 에 가깝다. 자른 경계의 칸은 뺀다."""
    P = np.asarray(o3d.io.read_point_cloud(str(room["off"] / "normals.ply")).points)
    ratio = {}
    for k, d in room.items():
        mesh = o3d.geometry.TriangleMesh()
        for p in sorted((d / "tiles" / "models").glob("f1_struct_*/visual.obj")):
            mesh += o3d.geometry.TriangleMesh(o3d.io.read_triangle_mesh(str(p)))
        ratio[k] = m34.floor_hole_ratio(mesh, P)
    assert ratio["on"] <= ratio["off"] and ratio["on"] < 0.005, ratio
