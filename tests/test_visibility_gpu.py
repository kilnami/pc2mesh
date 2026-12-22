"""
32번 '보이는 센서 찾기'의 GPU판 (32b_visibility_gpu.py)이 CPU판 (visible_viewpoints)과 같은 결과를 내는지 본다.

합성 방 하나 (가운데 상자가 시선을 막는다)로 두 판을 돌려, 점마다 고른 센서 번호와 '보였는지'가 정확히 같아야 한다.
GPU판은 torch + CUDA가 있는 파이썬이 필요하다. 환경변수 PC2MESH_GPU_PYTHON 이 가리키는 파이썬을, 없으면 지금 파이썬을 쓰고,
거기서 CUDA를 쓸 수 없으면 이 시험은 건너뛴다 (CUDA 없는 컴퓨터에서는 건너뛰는 게 정상이다).

실행:
  pytest tests/test_visibility_gpu.py -rs                                  # -rs: 건너뛴 이유도 보여 준다
  PC2MESH_GPU_PYTHON=~/venvs/sam3/bin/python pytest tests/test_visibility_gpu.py   # torch+CUDA 파이썬을 따로 줄 때
"""
import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

ROOT = Path(__file__).resolve().parent.parent

ROOM_SIZE_M = (6.0, 5.0, 2.6)                   # 방 크기 x, y, z [m]. 한 모서리가 원점
BOX_LO_M, BOX_HI_M = (2.2, 1.8, 0.0), (3.2, 2.6, 0.9)  # 방 가운데의 상자 (가구) [m]. 바닥에 놓여 있다
POINTS_PER_M2 = 1500                            # 표면 점 밀도 [개/m²]. 점유 격자 한 칸 (OCC_CELL 0.05 m)에 평균 약 4개
N_SENSORS = 24                                  # 가상 센서 수 (LOS_CANDIDATES 8보다 많아야 후보가 갈린다)
SENSOR_WALL_MARGIN_M = 0.5                      # 센서를 벽에서 이만큼 안쪽에 둔다 [m]
SENSOR_BOX_MARGIN_M = 0.4                       # 센서를 상자에서 이만큼 떨어뜨린다 [m]
SENSOR_Z_M = (0.5, 1.5)                         # 센서 높이 [m]
SEED = 0
CUDA_PROBE_TIMEOUT_S = 120                      # torch를 불러 CUDA를 묻는 데 주는 시간 [s]


def box_surface(lo, hi, inward, rng):
    """직육면체 여섯 면 위의 무작위 점과 면의 법선. inward=True면 안쪽을, False면 바깥쪽을 향한다."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    points, normals = [], []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        m = int((hi[a] - lo[a]) * (hi[b] - lo[b]) * POINTS_PER_M2)
        for plane, toward_inside in ((lo[axis], 1.0), (hi[axis], -1.0)):
            p = np.empty((m, 3))
            p[:, a] = rng.uniform(lo[a], hi[a], m)
            p[:, b] = rng.uniform(lo[b], hi[b], m)
            p[:, axis] = plane
            n = np.zeros((m, 3))
            n[:, axis] = toward_inside if inward else -toward_inside
            points.append(p)
            normals.append(n)
    return np.vstack(points), np.vstack(normals)


def synthetic_room():
    """방 (안쪽 법선) + 가운데 상자 (바깥 법선) 점군과 가상 센서. 같은 시드면 항상 같다."""
    rng = np.random.default_rng(SEED)
    room_p, room_n = box_surface((0, 0, 0), ROOM_SIZE_M, True, rng)
    box_p, box_n = box_surface(BOX_LO_M, BOX_HI_M, False, rng)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.vstack([room_p, box_p]))
    pcd.normals = o3d.utility.Vector3dVector(np.vstack([room_n, box_n]))

    lo_box = np.asarray(BOX_LO_M) - SENSOR_BOX_MARGIN_M
    hi_box = np.asarray(BOX_HI_M) + SENSOR_BOX_MARGIN_M
    sensors = []
    while len(sensors) < N_SENSORS:  # 상자 근처는 건너뛰고 방 안 아무 데나 (경계에 딱 떨어지는 우연을 피하려고 무작위)
        xy = rng.uniform(SENSOR_WALL_MARGIN_M, np.asarray(ROOM_SIZE_M[:2]) - SENSOR_WALL_MARGIN_M)
        v = np.array([xy[0], xy[1], SENSOR_Z_M[len(sensors) % len(SENSOR_Z_M)]])
        if not np.all((v > lo_box) & (v < hi_box)):
            sensors.append(v)
    return pcd, np.array(sensors)


def can_use_cuda(python):
    """그 파이썬에서 torch를 불러 CUDA를 쓸 수 있는가."""
    code = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    try:
        return subprocess.run([python, "-c", code], capture_output=True, timeout=CUDA_PROBE_TIMEOUT_S).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.fixture()
def m32(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))  # '32_clean_normals'는 숫자로 시작해서 import 문을 못 쓴다
    return importlib.import_module("32_clean_normals")


@pytest.mark.parametrize("kind", ["missing", "not_executable"])
def test_unusable_gpu_python_falls_back_to_cpu(m32, monkeypatch, tmp_path, capsys, kind):
    """GPU 파이썬 경로가 틀려도 (없는 파일, 실행 권한 없는 파일) 32번이 죽지 않고 None을 돌려줘 CPU로 하게 한다. CUDA 없이도 돈다."""
    python = tmp_path / "no_such_python"
    if kind == "not_executable":
        python.write_text("#!/bin/sh\n")
        python.chmod(0o644)  # 읽기·쓰기만, 실행 권한 없음
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.zeros((3, 3)))
    pcd.normals = o3d.utility.Vector3dVector(np.tile([0.0, 0.0, 1.0], (3, 1)))
    monkeypatch.setenv(m32.GPU_PYTHON_ENV, str(python))

    assert m32.visible_viewpoints_gpu(pcd, np.array([[1.0, 1.0, 1.0]])) is None
    assert "CPU로 한다" in capsys.readouterr().out


def test_gpu_visibility_matches_cpu(m32, monkeypatch):
    python = os.environ.get(m32.GPU_PYTHON_ENV, "").strip() or sys.executable
    if not can_use_cuda(python):
        pytest.skip(f"CUDA를 쓸 수 있는 파이썬이 없다 ({python}에서 torch.cuda 를 못 씀). "
                    f"{m32.GPU_PYTHON_ENV} 에 torch+CUDA 파이썬을 주면 돈다")

    pcd, V = synthetic_room()
    cpu_index, cpu_seen = m32.visible_viewpoints(pcd, V)
    # 시험이 비어 있지 않은지: 막힌 점도 보이는 점도 있어야 가림 판정까지 비교된다
    assert cpu_seen.any() and not cpu_seen.all(), "합성 방이 가림을 만들지 못한다 (시험 입력을 고쳐야 한다)"

    monkeypatch.setenv(m32.GPU_PYTHON_ENV, python)
    found = m32.visible_viewpoints_gpu(pcd, V)
    assert found is not None, "GPU판이 실패해 CPU로 돌아갔다 (-s 로 돌리면 'GPU 보이는 센서 찾기 실패' 줄이 보인다)"
    gpu_index, gpu_seen = found

    n_index, n_seen = int((gpu_index != cpu_index).sum()), int((gpu_seen != cpu_seen).sum())
    assert n_index == 0 and n_seen == 0, (f"점 {len(cpu_index):,}개 중 센서 번호 {n_index:,}개, "
                                          f"seen {n_seen:,}개가 CPU판과 다르다")
