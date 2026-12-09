"""
스모크 테스트: 합성 방 하나로 파이프라인을 처음부터 끝까지 돌려서, 죽지 않고 대충 맞는 결과가 나오는지만 본다.

합성 방은 정답을 알고 크기가 작아서(점 13만 개) 전체가 몇 분 안에 끝난다. 정확한 숫자는 Poisson이 스레드 때문에 매번
조금 달라서 맞추지 않고, 기준선(이 값보다 나빠지면 무언가 깨진 것)만 둔다. 기준선은 합성 방에서 잰 값에 여유를 둔 것이다.
공장 같은 큰 현장의 문제는 여기서 못 잡는다.

스크립트는 임시 폴더에 복사해서 돌린다 (스크립트가 자기 옆의 data/ 에 쓰기 때문에, 이렇게 해야 내 data/ 를 건드리지 않는다).

실행:
  pytest                    # 전부. Gazebo(ign)가 없으면 그 부분만 건너뛴다
  pytest -m "not gazebo"    # Gazebo 없이
  pytest -k determin        # 이름에 determin 이 든 것만
  pytest -x                 # 처음 실패에서 멈춤
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HAS_GAZEBO = shutil.which("ign") is not None
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")


def gazebo(test):
    test = pytest.mark.gazebo(test)
    return pytest.mark.skipif(not HAS_GAZEBO, reason="ign(Gazebo Fortress)이 없다")(test)


class Workspace:
    """스크립트를 복사해 둔 임시 폴더. run()으로 스크립트를 돌리고 출력을 받는다."""

    def __init__(self, path):
        self.path = path

    def data(self, *parts):
        return self.path.joinpath("data", *parts)

    def run(self, script, *args, timeout=600):
        proc = subprocess.run([sys.executable, script, *args], cwd=self.path, env=ENV,
                              capture_output=True, text=True, timeout=timeout)
        assert proc.returncode == 0, (f"{script} {' '.join(args)} 실패 (종료 코드 {proc.returncode})\n"
                                      f"--- 출력 끝부분\n{proc.stdout[-2500:]}\n--- 오류\n{proc.stderr[-2500:]}")
        return proc.stdout


def grab(text, pattern, label):
    """출력에서 pattern 첫 줄을 찾는다. 못 찾으면 출력 형식이 바뀐 것이니 그 사실을 알려 준다."""
    m = re.search(pattern, text, re.M)
    assert m, f"출력에서 '{label}' 줄을 못 찾았다 (출력 형식이 바뀌었나?)\n--- 출력 끝부분\n{text[-2000:]}"
    return m


def number(s):
    return float(s.replace(",", ""))


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


# ── 단계별 준비물. 앞 단계가 실패하면 뒤 단계 시험은 '오류'로 표시된다 (어디서 깨졌는지 보인다) ──────────────

@pytest.fixture(scope="session")
def ws(tmp_path_factory):
    path = tmp_path_factory.mktemp("pc2mesh")
    for script in ROOT.glob("*.py"):
        shutil.copy(script, path)
    return Workspace(path)


@pytest.fixture(scope="session")
def scan(ws):
    return ws.run("21_make_synth_room.py", "--no-view")


@pytest.fixture(scope="session")
def normals(ws, scan):
    ws.run("22_preprocess.py", "--no-view")
    return ws.run("23_normals.py", "--no-view")


@pytest.fixture(scope="session")
def recon(ws, normals):
    return ws.run("24_reconstruct.py", "--no-view")


@pytest.fixture(scope="session")
def prepared(ws, scan):
    return ws.run("31_prepare.py", "data/synth_room.ply", "--name", "synth_room",
                  "--sensors", "data/synth_room_sensors.npy", "--no-view")


@pytest.fixture(scope="session")
def cleaned(ws, prepared):
    return ws.run("32_clean_normals.py", "synth_room", "--no-view")


@pytest.fixture(scope="session")
def scored(ws, cleaned):
    return ws.run("37_score_normals.py", "synth_room", "--ref", "data/synth_room.ply")


@pytest.fixture(scope="session")
def export(ws, cleaned):
    return ws.run("34_export.py", "synth_room", "--no-view")


@pytest.fixture(scope="session")
def pybullet(ws, export):
    return ws.run("35_check_pybullet.py", "synth_room")


@pytest.fixture(scope="session")
def pybullet_convex(ws, export):
    return ws.run("35_check_pybullet.py", "synth_room", "--convex")


@pytest.fixture(scope="session")
def gazebo_check(ws, export):
    return ws.run("36_check_gazebo.py", "synth_room")


@pytest.fixture(scope="session")
def tiles(ws, cleaned):
    return ws.run("38_tiles.py", "synth_room", "--grid", "2x1")


@pytest.fixture(scope="session")
def tiles_check(ws, tiles, export):
    return ws.run("39_check_tiles.py", "synth_room")


@pytest.fixture(scope="session")
def nav2(ws, tiles):
    return ws.run("40_nav2_map.py", "synth_room")


@pytest.fixture(scope="session")
def objects(ws):
    """가구 많은 합성 방(--clutter)을 처음부터 돌려 물체를 나눈다. 정답 물체는 21번이 안다."""
    ws.run("21_make_synth_room.py", "--clutter", "--no-view")
    ws.run("31_prepare.py", "data/synth_clutter.ply", "--name", "synth_clutter",
           "--sensors", "data/synth_clutter_sensors.npy", "--no-view")
    ws.run("32_clean_normals.py", "synth_clutter", "--no-view")
    return ws.run("42_objects.py", "synth_clutter", "--score-synth")


@pytest.fixture(scope="session")
def object_models(ws, objects):
    return ws.run("43_object_models.py", "synth_clutter", "--score-synth")


@pytest.fixture(scope="session")
def object_world(ws, object_models):
    """물체를 뺀 구조물 타일 + 물체 모델을 include 한 월드. 물체를 빼면 가짜 면이 줄어서 밀도 trim 을 낮춘다 (38번 --density-quantile)."""
    return ws.run("38_tiles.py", "synth_clutter", "--grid", "2x1", "--with-objects", "--density-quantile", "0.01",
                  "--out", "data/synth_clutter/tiles_obj")


@pytest.fixture(scope="session")
def seg_scores(ws, objects):
    return ws.run("47_score_seg.py", "synth_clutter")


@pytest.fixture(scope="session")
def support_variant(ws, cleaned):
    """받침을 넣어 만든 타일 패키지와, 거기서 받침을 뺀 사본. tiles 와 폴더가 겹치지 않게 따로 만든다."""
    dst = ws.data("synth_room_support")
    dst.mkdir(parents=True)
    for name in ("normals.ply", "inspect.json"):
        shutil.copy(ws.data("synth_room", name), dst / name)
    ws.run("38_tiles.py", "synth_room_support", "--grid", "2x1", "--floor-support")
    return ws.run("41_tiles_variant.py", "synth_room_support")


# ── 시험 ─────────────────────────────────────────────────────────────────────────────────────

def test_scan_writes_cloud_ground_truth_and_sensors(ws, scan):
    for name in ("synth_room.ply", "synth_room_gt.ply", "synth_room_sensors.npy"):
        assert ws.data(name).stat().st_size > 0, f"{name} 이 비었다"


def test_basic_sign_methods_match_ground_truth(normals):
    """23번이 스스로 채점한 뒤집힘 비율. 합성 방에서 sensor 0.3 %, tangent 0.0 %"""
    for method in ("sensor", "tangent"):
        flipped = number(grab(normals, rf"^\s*{method}\s+맞음\s+[\d.]+%\s+\|\s+옆으로 누움\s+[\d.]+%\s+\|\s+뒤집힘\s+([\d.]+)%",
                              f"{method} 뒤집힘").group(1))
        assert flipped <= 2, f"{method} 방식이 법선을 {flipped}% 뒤집었다"


def test_reconstruction_is_accurate(recon):
    """합성 방에서 Poisson raw 93.7 / 92.0 %, Ball Pivoting 99.7 / 87.0 % (정확도 / 완성도).
    정확도는 표면까지의 거리로 재서 법선이 통째로 뒤집혀도 거의 안 변한다. 부호 오류는 위 시험과 아래 채점 시험이 본다."""
    acc, comp = (number(g) for g in grab(recon, r"^\s*Poisson raw\s+[\d,]+\s+[\d.]+s\s+([\d.]+)%\s+([\d.]+)%", "Poisson raw").groups())
    assert acc >= 90 and comp >= 88, f"Poisson raw 정확도 {acc}% / 완성도 {comp}%"
    acc, comp = (number(g) for g in grab(recon, r"^\s*BallPivoting\s+[\d,]+\s+[\d.]+s\s+([\d.]+)%\s+([\d.]+)%", "BallPivoting").groups())
    assert acc >= 95 and comp >= 80, f"BallPivoting 정확도 {acc}% / 완성도 {comp}%"


def test_normal_signs_are_mostly_right(scored):
    """정답 법선과 비교해 최종 법선의 뒤집힘 0.3 %, 축이 맞는 점 99.2 %"""
    flipped = number(grab(scored, r"최종 normals\.ply\s+([\d.]+)%", "최종 법선 뒤집힘").group(1))
    axis = number(grab(scored, r"축이 맞는 점 ([\d.]+)%", "축이 맞는 점").group(1))
    assert flipped <= 1.5, f"최종 법선이 {flipped}% 뒤집혔다"
    assert axis >= 97, f"축이 맞는 점이 {axis}% 뿐이다"


def test_las_loader_reads_coordinates_and_color(tmp_path):
    """LAS 1.2 점 형식 2 파일을 직접 만들어서, 스케일·오프셋을 적용한 좌표와 색을 그대로 읽는지 본다."""
    import struct
    import numpy as np
    sys.path.insert(0, str(ROOT))
    import loaders
    rng = np.random.default_rng(0)
    n, scale, offset = 50, 0.001, np.array([10.0, 20.0, 1.0])
    ints = np.round((rng.uniform(-5, 5, (n, 3)) - offset) / scale).astype("<i4")
    rgb = rng.integers(0, 65536, (n, 3)).astype("<u2")
    rec = np.zeros((n, 26), np.uint8)                      # 점 형식 2: 앞 12 bytes 가 x, y, z, 20번째 byte 부터 R, G, B
    rec[:, :12] = ints.view(np.uint8).reshape(n, 12)
    rec[:, 20:26] = rgb.view(np.uint8).reshape(n, 6)
    header = bytearray(227)
    header[:4], header[24], header[25], header[104] = b"LASF", 1, 2, 2
    struct.pack_into("<HI", header, 94, 227, 227)          # 헤더 크기, 점 데이터 시작
    struct.pack_into("<H", header, 105, 26)
    struct.pack_into("<I", header, 107, n)
    struct.pack_into("<6d", header, 131, scale, scale, scale, *offset)
    path = tmp_path / "t.las"
    path.write_bytes(bytes(header) + rec.tobytes())
    pcd = loaders.load_cloud(path)
    assert np.allclose(np.asarray(pcd.points), ints * scale + offset), "LAS 좌표가 다르다"
    assert np.allclose(np.asarray(pcd.colors), rgb / 65535.0), "LAS 색이 다르다"


def test_find_walls_scales_width_rule_to_small_rooms():
    """3.0 x 2.0 m 방: 짧은 벽(2.0 m)은 폭 기준 3 m 에 걸려서 4장 중 2장만 찾았다. 폭 기준을 방 크기에 맞추면 4장 다 찾는다 (S3DIS 사무실의 서쪽 벽 2.95 m 가 같은 이유로 빠졌다)."""
    import importlib
    import numpy as np
    sys.path.insert(0, str(ROOT))
    m34 = importlib.import_module("34_export")
    rng = np.random.default_rng(0)
    pts, nrm = [], []
    sx, sy, h, step = 3.0, 2.0, 2.5, 0.015
    for axis, length, fixed, normal in [(0, sx, 0.0, (0, 1)), (0, sx, sy, (0, -1)), (1, sy, 0.0, (1, 0)), (1, sy, sx, (-1, 0))]:
        u, z = np.meshgrid(np.arange(0, length, step), np.arange(0.0, h, step))
        u, z = u.ravel(), z.ravel()
        xy = np.c_[u, np.full_like(u, fixed)] if axis == 0 else np.c_[np.full_like(u, fixed), u]
        pts.append(np.c_[xy + rng.normal(0, 0.003, xy.shape), z])
        nrm.append(np.tile([normal[0], normal[1], 0.0], (len(u), 1)))
    P, N = np.vstack(pts), np.vstack(nrm)
    rule = m34.WALL_MIN_REL
    try:
        m34.WALL_MIN_REL = 1e9                   # 예전 규칙: 폭 3 m 고정
        old = len(m34.find_walls(P, N))
        m34.WALL_MIN_REL = rule
        new = len(m34.find_walls(P, N))
    finally:
        m34.WALL_MIN_REL = rule
    assert old == 2, f"예전 규칙에서는 긴 벽 2장만 찾아야 시험이 의미가 있다: {old}장"
    assert new == 4, f"방 크기에 맞춘 규칙은 벽 4장을 찾아야 한다: {new}장"


def test_prepare_is_deterministic(ws, scan):
    """같은 입력을 두 번 준비하면 파일이 똑같아야 한다 (바닥 맞추기의 RANSAC 시드 고정을 지킨다)."""
    for tag in ("a", "b"):
        ws.run("31_prepare.py", "data/synth_room.ply", "--name", f"determ_{tag}",
               "--sensors", "data/synth_room_sensors.npy", "--no-view")
    a, b = ws.data("determ_a"), ws.data("determ_b")
    assert md5(a / "prepared.ply") == md5(b / "prepared.ply"), "같은 입력인데 prepared.ply 가 다르다"
    tilt = [json.loads((d / "inspect.json").read_text())["tilt_deg"] for d in (a, b)]
    assert tilt[0] == tilt[1], f"바닥 기울기가 다르다: {tilt}"


def test_export_writes_simulator_files(ws, export):
    folder = ws.data("synth_room", "export")
    for name in ("visual.obj", "visual.mtl", "visual_0.png", "visual.glb", "collision.obj",
                 "scene.urdf", "scene.sdf", "model.config"):
        assert (folder / name).stat().st_size > 0, f"export/{name} 이 없거나 비었다"
    m = grab(export, r"\[선택\] 보기용 ([\d,]+)개.*?충돌용 ([\d,]+)개", "삼각형 수 선택")
    visual, collision = number(m.group(1)), number(m.group(2))
    assert collision < visual, f"충돌용({collision:.0f})이 보기용({visual:.0f})보다 작아야 한다"


def test_urdf_keeps_concave_on_collision(ws, export):
    """concave="yes" 는 <collision> 에 붙어야 PyBullet이 먹는다. <link> 에 붙으면 무시된다."""
    urdf = ws.data("synth_room", "export", "scene.urdf").read_text()
    assert re.search(r'<collision\b[^>]*concave="yes"', urdf), "<collision> 에 concave=\"yes\" 가 없다"


def test_export_patches_floor_holes_in_collision_mesh(export):
    """충돌용 바닥 구멍 12 % → 0.0 %. 칸 중심 한 점으로 재서 패치를 깐 칸은 거의 0 이 나온다 (그래서 아주 낮게만 본다)."""
    before, after = (number(g) for g in grab(export, r"\[바닥 패치\] 충돌용 바닥 구멍 ([\d.]+)% → ([\d.]+)%", "바닥 패치").groups())
    assert after <= 0.5, f"패치를 깔았는데도 바닥 구멍이 {after}% 남았다 (전 {before}%)"
    unseen = number(grab(export, r"바닥 점이 없는 자리\(물체 밑 등\) ([\d.]+) ㎡ 메움", "못 본 바닥").group(1))
    assert unseen >= 3, f"물체 밑 바닥을 {unseen} ㎡ 만 메웠다 (합성 방은 상자와 둥근 물체 밑 등 약 6.8 ㎡)"


def test_export_adds_wall_skirt_to_both_meshes(export):
    """합성 방에서 벽 4장을 찾고, 바닥에서 떠 있는 열 10개(폭 1 m)를 바닥까지 채운다. 라이다가 보기용을 보므로 충돌용·보기용 둘 다에 넣는다."""
    m = grab(export, r"\[벽 치마\] 벽 (\d+)장에서 바닥에서 떠 있는 열 (\d+)개", "벽 치마")
    walls, columns = number(m.group(1)), number(m.group(2))
    assert walls == 4, f"합성 방의 벽은 4장이다: {walls:.0f}장을 찾았다"
    assert columns >= 3, f"떠 있는 벽 열을 {columns:.0f}개만 채웠다 (합성 방은 약 10개)"


def test_objects_are_split_from_structure(ws, objects):
    """합성 방의 정답 물체 9개 중 8개를 한 덩어리로 찾는다 (책상 하나는 상판 밑면이 거의 안 찍혀 둘로 쪼개진다).
    구조물(벽 4장, 지붕 1층)은 빼고, 물체로 나온 점은 거의 다 정답 물체 점이어야 한다."""
    m = grab(objects, r"정답 물체 (\d+)개 중 ok (\d+)개\. 물체 덩어리 (\d+)개 중 대부분이 정답 물체가 아닌 것 (\d+)개", "채점 요약")
    total, ok, _, fake = (number(g) for g in m.groups())
    assert ok >= 7, f"정답 물체 {total:.0f}개 중 {ok:.0f}개만 맞게 나눴다 (합성 방은 8개)\n" + objects[-2500:]
    assert fake == 0, f"정답 물체가 아닌 점이 대부분인 덩어리가 {fake:.0f}개 나왔다"
    assert "벽 4장" in objects, "합성 방의 벽은 4장이다"
    assert len(json.loads(ws.data("synth_clutter", "objects.json").read_text())["objects"]) >= 9


def test_ap_and_pq_follow_hand_computed_cases():
    """정답 단위 둘(A: 0~39, B: 40~79)과 void 20점의 작은 예제를 손으로 계산한 값과 맞춘다.
    완벽 → AP25·AP50·PQ 모두 1. 둘이 한 덩어리 → IoU 가 0.5 라서 AP25 0.5, AP50 0, PQ 0. A 가 둘로 쪼개짐 → AP25 2/3, AP50 1/6, PQ 0.4.
    void 위의 예측은 틀린 예측으로 세지 않는다. 점수가 있으면 PR 곡선을 그리고, 없으면 AP = 정밀도 x 재현율 이다."""
    import importlib
    import numpy as np
    sys.path.insert(0, str(ROOT))
    m47 = importlib.import_module("47_score_seg")

    def seg(*ranges):
        a = np.full(100, -1)
        for k, (s, e) in enumerate(ranges):
            a[s:e] = k
        return a

    gt, valid = seg((0, 40), (40, 80)), np.ones(100, bool)
    valid[80:] = False

    def score(pred):
        return [m47.instance_ap(pred, gt, valid, t)["ap"] for t in (0.25, 0.5)] + [m47.panoptic_things(pred, gt, valid)["pq"]]

    on_void = np.where(np.arange(100) >= 80, 2, seg((0, 40), (40, 80)))
    for name, pred, want in [("완벽", seg((0, 40), (40, 80)), [1, 1, 1]), ("둘이 합침", seg((0, 80)), [0.5, 0, 0]),
                             ("A 가 쪼개짐", seg((0, 20), (20, 40), (40, 80)), [2 / 3, 1 / 6, 0.4]), ("void 위 예측", on_void, [1, 1, 1])]:
        assert score(pred) == pytest.approx(want), f"{name}: {score(pred)} (손으로 구한 값 {want})"

    pred = np.full(100, -1)                      # 0: A, 1: B, 2·3: 정답 없는 곳의 가짜 (void 가 없으면 틀린 예측)
    pred[0:40], pred[40:80], pred[80:90], pred[90:100] = 0, 1, 2, 3
    everything = np.ones(100, bool)
    ranked = m47.instance_ap(pred, gt, everything, 0.5, scores={0: 0.9, 1: 0.8, 2: 0.95, 3: 0.1})["ap"]
    assert ranked == pytest.approx(2 / 3), f"가짜가 맨 앞과 맨 뒤에 있을 때 PR 곡선 AP: {ranked}"
    assert m47.instance_ap(pred, gt, everything, 0.5)["ap"] == pytest.approx(0.5), "점수가 없으면 AP = 정밀도(0.5) x 재현율(1)"


def test_standing_clutter_counts_only_what_stands_on_the_floor():
    """S3DIS clutter 인스턴스 셋: 바닥에 선 것(밑 0.05 m), 책상 위(0.8 m), 천장 쪽(2.2 m). 바닥에 선 것만 물체로 센다."""
    import importlib
    import numpy as np
    sys.path.insert(0, str(ROOT))
    m47 = importlib.import_module("47_score_seg")

    def blob(z0, n=20):
        return np.column_stack([np.linspace(0, 1, n), np.zeros(n), np.linspace(z0, z0 + 0.5, n)])

    floor = np.column_stack([np.linspace(0, 3, 50), np.ones(50), np.zeros(50)])
    P = np.vstack([floor, blob(0.05), blob(0.8), blob(2.2)])
    cn = np.array(["floor"] * 50 + ["clutter"] * 60)
    inst = np.array([-1] * 50 + [0] * 20 + [1] * 20 + [2] * 20)
    mask = m47.standing_clutter(P, cn, inst)
    assert mask[70:90].tolist() == [False] * 20 and mask[90:].sum() == 0, "책상 위·천장 쪽 clutter 는 뺀다"
    assert mask[50:70].all() and not mask[:50].any(), "바닥에 선 clutter 만 물체다"
    assert not m47.standing_clutter(P, np.array(["wall"] * 110), inst).any(), "바닥 점이 없으면 아무것도 세지 않는다"


def test_seg_scores_on_synth_room(ws, seg_scores):
    """합성 방: 정답 물체 9개를 IoU > 0.5 로 전부 맞추고, 책상·배관이 조각난 틀린 예측이 3개 있다 (AP50 0.75, PQ 0.91)."""
    ap25, ap50 = (number(g) for g in grab(seg_scores, r"AP25 ([\d.]+)\s+AP50 ([\d.]+)", "AP").groups())
    pq, things, stuff = (number(g) for g in grab(seg_scores, r"PQ ([\d.]+)\s+\(물체 ([\d.]+), 구조물 ([\d.]+)\)", "PQ").groups())
    assert ap50 >= 0.6 and ap25 >= ap50, f"AP25 {ap25}, AP50 {ap50} (합성 방은 0.75, 0.75)\n" + seg_scores[-2500:]
    assert pq >= 0.85 and things >= 0.65 and stuff >= 0.9, f"PQ {pq} (물체 {things}, 구조물 {stuff}). 합성 방은 0.91 (0.77, 0.96)"
    assert ws.data("synth_clutter", "score_seg.json").exists()


def test_object_models_match_ground_truth(ws, object_models):
    """물체 덩어리마다 모델 폴더를 만든다 (합성 방 11개). 정답 물체 표면 3 cm 이내 비율이 평균 정확도 92.8%, 완성도 93.9% 였다."""
    n = number(grab(object_models, r"\[저장\] 모델 (\d+)개", "모델 수").group(1))
    assert n >= 9, f"물체 모델이 {n:.0f}개뿐이다 (합성 방은 11개)"
    acc, comp = (number(g) for g in grab(object_models, r"정답 비교 평균: 정확도 ([\d.]+)%, 완성도 ([\d.]+)%", "정답 비교").groups())
    assert acc >= 85 and comp >= 85, f"물체 모델이 정답과 많이 다르다: 정확도 {acc}%, 완성도 {comp}%"
    for model in sorted(ws.data("synth_clutter", "objects", "models").iterdir()):
        for name in ("visual.obj", "collision.obj", "model.sdf", "model.config"):
            assert (model / name).exists(), f"{model.name}/{name} 이 없다"


def test_object_world_includes_models_and_covers_floor(ws, object_world):
    """월드가 물체 모델을 pose 와 함께 include 하고, 타일에서 물체를 뺀 자리의 바닥 구멍을 패치가 덮는다."""
    pkg = ws.data("synth_clutter", "tiles_obj")
    world = (pkg / "world.sdf").read_text()
    posed = re.findall(r"<uri>model://f1_obj_\d+</uri>\s*<name>[^<]*</name>\s*<pose>([^<]*)</pose>", world)
    assert len(posed) >= 9, f"pose 가 있는 물체 include 가 {len(posed)}개뿐이다 (합성 방은 11개)"
    assert all(len(p.split()) == 6 for p in posed), f"pose 는 x y z roll pitch yaw 여섯 개여야 한다: {posed[:2]}"
    assert "f1_struct_x0y0" in world and "f1_struct_x1y0" in world, "타일 include 가 빠졌다"
    assert len(json.loads((pkg / "objects.json").read_text())["objects"]) == len(posed)
    holes = [number(g) for g in re.findall(r"\[바닥 패치\] 충돌용 바닥 구멍 [\d.]+% → ([\d.]+)%", object_world)]
    assert len(holes) == 2 and max(holes) <= 0.5, f"물체를 뺀 뒤에도 바닥 구멍이 남았다: {holes}"
    assert re.search(r"\[물체\] 모델 \d+개의 점 [\d,]+개를 타일에서 뺀다", object_world), "타일에서 물체 점을 뺀다는 줄이 없다"


def test_structure_world_is_the_same_tiles_without_objects_and_visual_floor_is_filled(ws, object_world, tiles):
    """물체를 뺀 구조물 타일만 쓰는 world_structure.sdf: 타일 include 는 world.sdf 와 같고 물체는 없다. 물체를 뺀 자리의 보기용 바닥 구멍도 메운다
    (충돌용만 메우면 물체 없는 월드를 눈으로 볼 때 바닥에 구멍이 뚫려 보인다). 물체가 없는 패키지에는 보기용 패치도 world_structure.sdf 도 없다."""
    pkg = ws.data("synth_clutter", "tiles_obj")
    world, structure = (pkg / "world.sdf").read_text(), (pkg / "world_structure.sdf").read_text()
    tile_uris = re.findall(r"<uri>model://(f1_struct_\w+)</uri>", world)
    assert tile_uris and tile_uris == re.findall(r"<uri>model://(f1_struct_\w+)</uri>", structure), "두 월드의 타일이 같아야 한다"
    assert "f1_obj_" not in structure and "f1_obj_" in world, "world_structure.sdf 에는 물체가 없고 world.sdf 에는 있어야 한다"
    holes = [(number(a), number(b)) for a, b in re.findall(r"\[보기용 바닥 패치\] 보기용 바닥 구멍 ([\d.]+)% → ([\d.]+)%", object_world)]
    assert len(holes) == 2, f"타일마다 보기용 바닥 패치 줄이 있어야 한다: {holes}"
    assert max(after for _, after in holes) <= 0.5, f"보기용 바닥 구멍이 남았다 (전 → 후): {holes}"
    assert sum(before for before, _ in holes) > 0, "물체를 뺐는데 보기용 바닥 구멍이 하나도 없었다. 패치가 필요 없는 장면이면 이 시험이 아무것도 안 잰 것이다"
    assert "[보기용 바닥 패치]" not in tiles, "물체를 빼지 않은 패키지에는 보기용 패치를 기본으로 넣지 않는다"
    assert not (ws.data("synth_room", "tiles") / "world_structure.sdf").exists()


def test_level_prefix_names_floors():
    sys.path.insert(0, str(ROOT))
    from common import level_prefix
    assert [level_prefix(x) for x in ("1F", "2f", "12F", "B1", " 3F ")] == ["f1", "f2", "f12", "b1", "f3"]
    with pytest.raises(ValueError):
        level_prefix("roof")


def test_uid_follows_the_box_not_the_model_number():
    """분할을 다시 돌리면 모델 번호(점 수 순위)가 바뀐다. uid 는 월드 상자가 겹치는 이전 물체에서 이어받아야 하고,
    사라진 번호는 다시 쓰지 않는다. 둘이 같은 이전 물체에 겹치면 더 많이 겹친 쪽만 이어받는다."""
    import importlib
    sys.path.insert(0, str(ROOT))
    m48 = importlib.import_module("48_world_index")
    box = lambda x, y, s=1.0: [x, y, 0.0, x + s, y + s, 1.0]
    prev = [dict(uid="f1-0001", bbox=box(0, 0)), dict(uid="f1-0002", bbox=box(5, 0)), dict(uid="f1-0003", bbox=box(9, 9))]
    # 순서가 바뀌고 상자가 5 cm 움직임. (9, 9)는 사라지고 (20, 20)이 새로 생김
    new = [dict(bbox=box(20, 20)), dict(bbox=box(5.05, 0.0)), dict(bbox=box(0.05, 0.0))]
    uid, nxt, retired = m48.assign_uids(new, prev, "f1", 4)
    assert uid == ["f1-0004", "f1-0002", "f1-0001"], uid
    assert nxt == 5 and retired == ["f1-0003"], (nxt, retired)
    both = [dict(bbox=box(0.0, 0.0)), dict(bbox=box(0.4, 0.0))]   # 둘 다 f1-0001 과 겹침 (첫째가 더 많이)
    uid, nxt, _ = m48.assign_uids(both, prev[:1], "f1", 4)
    assert uid == ["f1-0001", "f1-0004"], uid
    far = m48.assign_uids([dict(bbox=box(3, 3))], prev[:1], "f1", 4)[0]
    assert far == ["f1-0004"], "겹치지 않으면 이어받지 않는다"


def test_world_index_lists_tiles_objects_and_keeps_uids(ws, object_world):
    """48번: 색인의 타일·물체 수와 삼각형 합이 38번 출력과 맞고, tiles.json 은 그대로이며, 다시 만들어도 uid 와 해시가 같다."""
    pkg = ws.data("synth_clutter", "tiles_obj")
    tiles_before = (pkg / "tiles.json").read_bytes()
    ws.run("48_world_index.py", "synth_clutter", "--pkg", "data/synth_clutter/tiles_obj")
    first = json.loads((pkg / "world_index.json").read_text())
    assert first["schema"] == "pc2mesh_world_index/v1" and first["checks"]["ok"], first["checks"]
    assert (pkg / "tiles.json").read_bytes() == tiles_before, "48번이 플랫폼이 읽는 tiles.json 을 건드렸다"
    objs = json.loads((pkg / "objects.json").read_text())["objects"]
    assert len(first["tiles"]) == 2 and len(first["objects"]) == len(objs)
    worlds = {w["file"]: w for w in first["worlds"]}
    assert set(worlds) == {"world.sdf", "world_structure.sdf"}, worlds
    assert worlds["world.sdf"]["objects"] == len(objs) and worlds["world_structure.sdf"]["objects"] == 0 and worlds["world_structure.sdf"]["tiles"] == 2
    names = {t["model"] for t in first["tiles"]}
    assert all(o["tile"] in names for o in first["objects"]), "소속 타일이 없는 물체가 있다"
    assert sorted(m for t in first["tiles"] for m in t["objects"]) == sorted(o["model"] for o in first["objects"]), "타일의 물체 목록이 빠짐없이 한 번씩이어야 한다"
    stated = int(number(grab(object_world, r"보기용 삼각형 합 ([\d,]+)개", "38번의 보기용 삼각형 합").group(1)))
    assert first["totals"]["visual_triangles"] == stated, "색인의 삼각형 합이 38번 출력과 다르다"
    ws.run("48_world_index.py", "synth_clutter", "--pkg", "data/synth_clutter/tiles_obj")
    second = json.loads((pkg / "world_index.json").read_text())
    assert [o["uid"] for o in second["objects"]] == [o["uid"] for o in first["objects"]], "다시 만들었더니 uid 가 바뀌었다"
    assert [t["sha256"] for t in second["tiles"]] == [t["sha256"] for t in first["tiles"]], "같은 파일인데 해시가 바뀌었다"
    assert second["retired"] == [] and second["uid_next"] == first["uid_next"]


def test_level_name_reaches_tiles_json_and_model_names(ws, cleaned):
    """38번 --level 2F: tiles.json 의 level 이 2F 이고 모델 이름이 f2_struct_*. 48번은 이름과 층이 맞는지 확인한다."""
    ws.run("38_tiles.py", "synth_room", "--grid", "2x1", "--level", "2F", "--out", "data/synth_room/tiles_2f")
    pkg = ws.data("synth_room", "tiles_2f")
    rows = json.loads((pkg / "tiles.json").read_text())["tiles"]
    assert [r["level"] for r in rows] == ["2F", "2F"] and all(r["model"].startswith("f2_struct_") for r in rows), rows
    assert "f2_struct_x0y0" in (pkg / "world.sdf").read_text()
    ws.run("48_world_index.py", "synth_room", "--pkg", "data/synth_room/tiles_2f")
    index = json.loads((pkg / "world_index.json").read_text())
    assert [l["level"] for l in index["levels"]] == ["2F"] and index["checks"]["ok"], index["checks"]
    rows[0]["level"] = "1F"                       # 층과 모델 이름이 어긋난 패키지는 확인에서 걸려야 한다
    (pkg / "tiles.json").write_text(json.dumps(dict(schema="world_tiles/v1", tiles=rows)))
    ws.run("48_world_index.py", "synth_room", "--pkg", "data/synth_room/tiles_2f", "--out", "data/synth_room/mismatch.json")
    bad = json.loads(ws.data("synth_room", "mismatch.json").read_text())
    assert not bad["checks"]["ok"] and any("접두사" in p for p in bad["checks"]["problems"]), bad["checks"]


def test_tiles_refuse_objects_made_for_another_level(ws, object_models):
    """43번은 1F 로 만들었는데 38번을 --level 2F 로 돌리면 층이 어긋나므로 멈춘다."""
    proc = subprocess.run([sys.executable, "38_tiles.py", "synth_clutter", "--grid", "2x1", "--with-objects", "--level", "2F",
                           "--out", "data/synth_clutter/tiles_wrong_level"], cwd=ws.path, env=ENV, capture_output=True, text=True, timeout=600)
    assert proc.returncode != 0 and "--level" in proc.stderr, (proc.returncode, proc.stderr[-800:])


def test_adaptive_split_halves_only_dense_tiles_and_drops_empty_ones():
    """점이 있는 바닥 면적이 상한을 넘는 타일만 반으로 가른다. L 자 바닥(500 m²)의 빈 구석에는 타일을 만들지 않고,
    갈라진 타일은 겹치지도 비지도 않으며 면적 합이 그대로다. 이웃은 이름이 아니라 경계 좌표로 찾는다 (T자 이음매 포함)."""
    import importlib
    import numpy as np
    sys.path.insert(0, str(ROOT))
    m38 = importlib.import_module("38_tiles")
    rng = np.random.default_rng(0)
    rect = lambda x0, y0, x1, y1, n: np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), rng.uniform(0, 2.5, n)]
    P = np.vstack([rect(0, 0, 40, 10, 200_000), rect(30, 10, 40, 20, 50_000)])    # 40 x 10 m 에 오른쪽 위 10 x 10 m 가 더 있는 L 자
    cells = m38.occupied_cells(P)
    base = [dict(name="f1_struct_x0y0", bounds=[-0.05, -0.05, 40.05, 20.05])]
    assert abs(m38.occupied_area(cells, [-1, -1, 41, 21]) - 500) < 1, "점이 있는 면적이 500 m² 여야 한다"
    assert len(m38.split_tiles(base, cells, 500)) == 1, "상한 이하면 가르지 않는다"
    tiles = m38.split_tiles(base, cells, 120)
    assert all(t["area"] <= 120 for t in tiles), [t["area"] for t in tiles]
    assert abs(sum(t["area"] for t in tiles) - 500) < 1, "갈라서 면적이 늘거나 줄었다 (겹치거나 빠졌다)"
    assert len({t["name"] for t in tiles}) == len(tiles) and all(t["name"].startswith("f1_struct_x0y0_") for t in tiles), [t["name"] for t in tiles]
    assert not any(t["bounds"][0] < 29.9 and t["bounds"][1] > 10.1 for t in tiles), "빈 구석(왼쪽 위)에 타일이 있다"
    for a in tiles:                                                                 # 겹침 없음: 두 타일의 겹친 넓이가 0
        for b in tiles:
            if a is not b:
                ox = min(a["bounds"][2], b["bounds"][2]) - max(a["bounds"][0], b["bounds"][0])
                oy = min(a["bounds"][3], b["bounds"][3]) - max(a["bounds"][1], b["bounds"][1])
                assert not (ox > 1e-6 and oy > 1e-6), (a["name"], b["name"])
    pairs = m38.touching_pairs(tiles)
    spans = sorted((round(lo, 1), round(hi, 1)) for _, b, axis, _, lo, hi in pairs if axis == 1)
    assert spans == [(20.0, 30.0), (30.0, 40.0)], f"큰 타일 하나에 작은 타일 둘이 닿는 T자 구간을 찾아야 한다: {spans}"
    grid = [dict(name=f"g{i}{j}", bounds=[i * 10.0, j * 10.0, i * 10.0 + 10, j * 10.0 + 10]) for i in range(2) for j in range(2)]
    assert len(m38.touching_pairs(grid)) == 4, "2 x 2 격자는 이웃이 네 쌍이다 (대각선은 아니다)"


def test_adaptive_tiles_package_is_valid_for_the_platform_rules(ws, cleaned):
    """38번 --adaptive: 작은 방(6.2 x 4.2 m, --grid 1x1)을 면적 상한 14 m² 로 가르면 반으로 갈라진 타일 둘이 나오고, 이름은 유일하며, 경계가 겹치지 않고
    맞닿은 곳마다 이음매 줄이 나온다 (플랫폼도 이름이 아니라 tiles.json bounds 로 보므로 격자일 필요가 없다).
    더 가르지 않는 것도 확인한다: 반으로 갈랐을 때 긴 변이 MIN_TILE_SIDE(3 m)보다 짧아지면 상한을 넘어도 멈춘다."""
    out = ws.run("38_tiles.py", "synth_room", "--grid", "1x1", "--adaptive", "--split-area", "14", "--out", "data/synth_room/tiles_adaptive")
    pkg = ws.data("synth_room", "tiles_adaptive")
    rows = json.loads((pkg / "tiles.json").read_text())["tiles"]
    names = [r["model"] for r in rows]
    assert names == ["f1_struct_x0y0_a", "f1_struct_x0y0_b"], f"반으로 갈라 _a/_b 두 타일이 나와야 한다: {names}"
    world = (pkg / "world.sdf").read_text()
    assert all(re.search(rf"<uri>model://{n}</uri>", world) for n in names), "world.sdf 가 타일을 한 번씩 include 해야 한다"
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            ox = min(a["bounds"][2], b["bounds"][2]) - max(a["bounds"][0], b["bounds"][0])
            oy = min(a["bounds"][3], b["bounds"][3]) - max(a["bounds"][1], b["bounds"][1])
            assert not (ox > 0.001 and oy > 0.001), f"{a['model']} 와 {b['model']} 의 경계가 겹친다"
    sys.path.insert(0, str(ROOT))
    import importlib
    pairs = importlib.import_module("38_tiles").touching_pairs([dict(name=r["model"], bounds=r["bounds"]) for r in rows])
    seams = re.findall(r"^  (\S+) \| (\S+)\s+visual", out, re.M)
    assert len(seams) == len(pairs) == 1, f"맞닿은 쌍 {len(pairs)}개마다 이음매 줄이 있어야 한다: {seams}"
    assert re.search(r"\[적응 분할\] 칸 1개 → 타일 \d+개", out), "적응 분할 줄이 없다"


def test_select_objects_keeps_small_things_in_the_structure_instead_of_deleting_them():
    """목표 크기보다 작은 덩어리는 모델로 만들지 않되 지우지 않는다 (skipped 로 남아 구조물(타일)에 그대로 있다). 이유는 우선순위대로:
    라벨에 점 없음 -> 점 수 부족 -> 검토 목록 -> 목표 크기 미만. 검토 목록은 번호가 아니라 상자 겹침으로 맞춘다."""
    import importlib
    sys.path.insert(0, str(ROOT))
    m43 = importlib.import_module("43_object_models")
    box = lambda i, lo, hi, pts=1000: dict(id=i, points=pts, min=lo, max=hi, kind="standing")
    objs = [box(0, [0, 0, 0], [1.4, 0.8, 0.75]),            # 책상 크기 (0.84 m³)
            box(1, [3, 0, 0], [3.5, 0.5, 0.5]),             # 상자 (0.125 m³): 목표 미만
            box(2, [6, 0, 0], [6.5, 0.5, 2.0], pts=100),    # 점 부족
            box(3, [9, 0, 0], [9.4, 3.0, 2.5]),             # 검토 목록에 있는 칸막이
            box(4, [12, 0, 0], [13, 1, 1]),                 # 라벨에 점이 없는 것
            box(5, [15, 0, 0], [16.4, 0.8, 0.75])]          # 책상 크기
    counts = {0: 900, 1: 900, 2: 90, 3: 900, 4: 0, 5: 900}
    review = [dict(bbox=[9.05, 0.1, 0.0, 9.45, 3.1, 2.45], why="유리 칸막이")]                # 상자가 조금 어긋나도 이어진다
    todo, skipped = m43.select_objects(objs, counts, 300, min_volume=m43.parse_size("1.2x0.6x0.75") * 0.5, review=review)
    assert [o["id"] for o in todo] == [0, 5], [o["id"] for o in todo]
    reasons = {s["id"]: s["reason"] for s in skipped}
    assert set(reasons) == {1, 2, 3, 4}, reasons
    assert "목표 크기" in reasons[1] and "점 100개" in reasons[2] and "검토 목록: 유리 칸막이" in reasons[3] and "라벨에 점이 없다" in reasons[4], reasons
    todo_all, skipped_all = m43.select_objects(objs, counts, 300)                              # 목표 크기를 안 주면 부피로는 안 거른다
    assert [o["id"] for o in todo_all] == [0, 1, 3, 5] and {s["id"] for s in skipped_all} == {2, 4}
    assert abs(m43.parse_size("1.2x0.6x0.75") - 0.54) < 1e-9
    with pytest.raises(ValueError):
        m43.parse_size("1.2x0.6")


def test_review_candidates_flag_sheets_big_pieces_and_pillars_but_not_furniture():
    """검토 후보는 알리기만 한다. 얇은 판, 2 m 넘는 덩어리, 천장까지 닿는 가는 기둥은 후보이고 책상·의자 크기는 아니다."""
    import importlib
    import numpy as np
    sys.path.insert(0, str(ROOT))
    m43 = importlib.import_module("43_object_models")
    rng = np.random.default_rng(0)
    def box(sx, sy, sz, n=4000):
        P = rng.uniform(0, 1, (n, 3)) * [sx, sy, sz]
        return P, np.tile([0.0, 0.0, 1.0], (n, 1))
    assert m43.review_candidate_reasons(*box(1.4, 0.8, 0.75)) == [], "책상 크기는 후보가 아니다"
    assert m43.review_candidate_reasons(*box(0.5, 0.5, 0.9)) == [], "의자 크기는 후보가 아니다"
    sheet = m43.review_candidate_reasons(*box(1.5, 1.0, 0.02))
    assert any("얇은 판" in r for r in sheet), sheet
    assert any("큰 덩어리" in r for r in m43.review_candidate_reasons(*box(3.0, 1.0, 1.0)))
    assert any("기둥" in r for r in m43.review_candidate_reasons(*box(0.6, 0.6, 2.4)))


def test_target_size_leaves_small_objects_out_of_the_models_but_lists_them(ws, objects):
    """43번 --target-size: 합성 방의 물체 중 상자 부피가 중앙값 이상인 것만 모델이 되고, 나머지는 skipped.json 에 이유와 함께 남는다 (지워지지 않는다).
    기본(옵션 없음) 실행과 모델 수가 달라야 하고, 모델이 된 것은 목표 기준을 넘는다."""
    import numpy as np
    src = ws.data("synth_clutter")
    dst = ws.data("synth_clutter_t")
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("normals.ply", "inspect.json", "objects.npz", "objects.json"):
        shutil.copy(src / name, dst / name)
    objs = json.loads((dst / "objects.json").read_text())["objects"]
    vols = sorted(float(np.prod(np.subtract(o["max"], o["min"]))) for o in objs if o["points"] >= 300)
    cut = vols[len(vols) // 2]                                                       # 중앙값 부피 (모델 후보의 위쪽 절반만 남는다)
    ws.run("43_object_models.py", "synth_clutter_t", "--target-size", f"{cut:.4f}x1x1", "--target-factor", "1")
    made = json.loads((dst / "objects" / "objects.json").read_text())
    skipped = json.loads((dst / "objects" / "skipped.json").read_text())
    by_id = {o["id"]: o for o in objs}
    assert made["selection"]["min_volume"] and all(np.prod(np.subtract(by_id[r["id"]]["max"], by_id[r["id"]]["min"])) >= cut - 1e-6 for r in made["objects"]), "목표 기준 미만이 모델이 됐다"
    small = [s for s in skipped if "목표 크기" in s["reason"]]
    assert small and len(made["objects"]) < len([o for o in objs if o["points"] >= 300]), (len(made["objects"]), len(small))
    assert not {s["id"] for s in small} & {r["id"] for r in made["objects"]}, "건너뛴 물체가 모델 목록에도 있다"
    assert (dst / "objects" / "review_candidates.json").exists()


def test_pybullet_loads_the_collision_mesh(pybullet):
    """광선 일치 100 %, 60개 중 뚫고 빠진 공 3개 (합성 방은 책상 밑 같은 바닥 구멍이 있다)"""
    match = number(grab(pybullet, r"맞은 비율 ([\d.]+)%", "광선 일치율").group(1))
    fell = number(grab(pybullet, r"뚫고 빠짐 (\d+)개", "뚫고 빠진 공").group(1))
    assert match >= 99, f"PyBullet 높이가 메시와 {match}% 만 맞는다"
    assert fell <= 10, f"공 {fell:.0f}개가 뚫고 빠졌다"


def test_without_concave_the_scene_becomes_one_blob(pybullet_convex):
    """concave 를 빼면 볼록 껍질 하나가 돼서 높이가 메시와 안 맞는다 (5.5 %). 이 차이가 사라지면 concave 가 안 먹는 것이다."""
    match = number(grab(pybullet_convex, r"맞은 비율 ([\d.]+)%", "광선 일치율").group(1))
    assert match < 50, f"concave 를 뺐는데도 {match}% 가 맞는다"


@gazebo
def test_gazebo_accepts_the_sdf_and_balls_land(gazebo_check):
    """sdf 문법 검사 통과, 60개 중 42개가 표면 위에 남음 (DART)"""
    assert re.search(r"ign sdf -k scene\.sdf: Valid", gazebo_check), "ign sdf -k 가 Valid 를 안 냈다"
    stay = number(grab(gazebo_check, r"표면 위에 남음 (\d+)개", "표면 위에 남은 공").group(1))
    assert stay >= 30, f"표면 위에 남은 공이 {stay:.0f}개 뿐이다"


def test_tile_package_layout(ws, tiles):
    folder = ws.data("synth_room", "tiles")
    world = (folder / "world.sdf").read_text()
    names = [t["model"] for t in json.loads((folder / "tiles.json").read_text())["tiles"]]
    assert len(names) == 2, f"타일이 2개여야 한다: {names}"
    for name in names:
        model = folder / "models" / name
        assert name in world, f"world.sdf 가 {name} 을 불러오지 않는다"
        assert "floor_support" not in (model / "model.sdf").read_text(), "받침은 기본으로 넣지 않는다"
        mtl = (model / "visual.mtl").read_text()
        assert f"map_Kd texture_{name}.jpg" in mtl, "텍스처 이름이 타일마다 달라야 한다 (같으면 Gazebo가 섞어 쓴다)"
        assert (model / f"texture_{name}.jpg").stat().st_size > 0
        assert re.search(r"^vn ", (model / "collision.obj").read_text(), re.M), "충돌 OBJ 에 꼭짓점 법선(vn)이 없다"


def test_tiles_patch_floor_holes_in_collision_mesh(tiles):
    """타일마다 충돌용 바닥 구멍이 패치로 덮인다 (타일 경계에서 잘린 칸도 구멍으로 잡히므로 경계에서 자른 패치를 쓴다)."""
    after = [number(g) for g in re.findall(r"\[바닥 패치\] 충돌용 바닥 구멍 [\d.]+% → ([\d.]+)%", tiles)]
    assert len(after) == 2, f"타일 2개에서 바닥 패치 줄이 나와야 한다: {after}"
    assert max(after) <= 0.5, f"타일 충돌 메시에 바닥 구멍이 남았다: {after}"
    unseen = [number(g) for g in re.findall(r"바닥 점이 없는 자리\(물체 밑 등\) ([\d.]+) ㎡ 메움", tiles)]
    assert sum(unseen) >= 3, f"타일에서 물체 밑 바닥을 {sum(unseen):.1f} ㎡ 만 메웠다 (합성 방은 약 6.8 ㎡): {unseen}"


def test_tiles_add_wall_skirt(tiles):
    """벽은 점 전체에서 한 번 찾고(4장), 타일마다 치마를 넣는다. 타일 경계에서 잘라 쓴다."""
    walls = number(grab(tiles, r"\[벽\] 큰 수직 벽 평면 (\d+)장", "벽 찾기").group(1))
    assert walls == 4, f"합성 방의 벽은 4장이다: {walls:.0f}장"
    columns = [number(g) for g in re.findall(r"\[벽 치마\] 바닥에서 떠 있는 열 (\d+)개", tiles)]
    assert len(columns) == 2 and sum(columns) >= 3, f"타일 2개에서 치마 줄이 나와야 하고 열이 있어야 한다: {columns}"


def test_tile_seams_are_closed(tiles):
    """경계선 위 점이 상대 타일 메시에서 1 cm 이내인 비율. 합성 방에서 보기용 99 %, 충돌용 93 %"""
    visual = number(grab(tiles, r"visual\s+점\s+[\d,]+개: 1 cm 이내 (\d+)%", "보기용 이음매").group(1))
    collision = number(grab(tiles, r"collision\s+점\s+[\d,]+개: 1 cm 이내 (\d+)%", "충돌용 이음매").group(1))
    assert visual >= 90 and collision >= 80, f"이음매 1 cm 이내: 보기용 {visual}%, 충돌용 {collision}%"


@gazebo
def test_no_ball_falls_through_a_tile_seam(tiles_check):
    gaps = re.findall(r"경계 틈 (\d+)개", tiles_check)
    assert gaps, "경계 틈 줄을 못 찾았다 (출력 형식이 바뀌었나?)\n" + tiles_check[-2000:]
    assert all(g == "0" for g in gaps), f"타일 경계 틈으로 공이 빠졌다: {gaps}"


def test_nav2_maps_follow_platform_rules(ws, nav2):
    """위치 추정용과 장애물용 지도는 크기, 해상도, 원점이 같아야 하고 원점 yaw 는 0 이어야 한다."""
    folder = ws.data("synth_room", "nav2")
    sizes, origins, resolutions = [], [], []
    for kind in ("loc", "obs"):
        with open(folder / f"synth_room_{kind}.pgm", "rb") as f:
            assert f.readline().strip() == b"P5"
            sizes.append(f.readline().split())
        yaml = (folder / f"synth_room_{kind}.yaml").read_text()
        origins.append(grab(yaml, r"^origin:\s*\[(.*)\]", "origin").group(1))
        resolutions.append(grab(yaml, r"^resolution:\s*([\d.]+)", "resolution").group(1))
    assert sizes[0] == sizes[1], f"두 지도의 크기가 다르다: {sizes}"
    assert origins[0] == origins[1] and resolutions[0] == resolutions[1], "두 지도의 원점이나 해상도가 다르다"
    assert float(origins[0].split(",")[2]) == 0.0, "원점 yaw 는 0 이어야 한다"


def test_variant_removes_only_the_floor_support(ws, support_variant):
    base = ws.data("synth_room_support")
    for model in sorted((base / "tiles" / "models").glob("*/model.sdf")):
        assert "floor_support" in model.read_text(), "--floor-support 로 만든 패키지에는 받침이 있어야 한다"
    for model in sorted((base / "tiles_nosupport" / "models").glob("*/model.sdf")):
        assert "floor_support" not in model.read_text(), "41번이 받침을 못 뺐다"
    with zipfile.ZipFile(base / "tiles_nosupport.zip") as z:
        top = {name.split("/")[0] for name in z.namelist()}
    assert {"world.sdf", "tiles.json", "models"} <= top, f"zip 맨 위에 world.sdf 등이 있어야 한다: {sorted(top)}"
