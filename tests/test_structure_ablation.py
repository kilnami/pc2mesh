"""정답 구조물 제거 실험이 물체의 정답 경계를 이용하지 않는지 확인한다."""
import importlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
m42 = importlib.import_module("42_objects")
m46 = importlib.import_module("46_s3dis_structure_ablation")


def test_removing_wall_bridge_recovers_two_objects_with_fixed_evaluation_units():
    # 두 가구를 벽 점이 연결한다. 벽을 남기면 하나, 벽만 빼면 둘이어야 한다.
    grid = np.arange(8) * 0.03
    first = np.stack(np.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
    second = first + np.array([0.6, 0, 0])
    bridge = np.stack(np.meshgrid(np.arange(0.21, 0.61, 0.03), [0.09, 0.12, 0.15],
                                 [0.09, 0.12, 0.15]), axis=-1).reshape(-1, 3)
    P = np.vstack([first, second, bridge])
    cn = np.array(["chair"] * (len(first) + len(second)) + ["wall"] * len(bridge))
    inst = np.repeat([0, 1, 2], [len(first), len(second), len(bridge)])
    names = ["chair_1", "chair_2", "wall_1"]
    before = np.full(len(P), m42.SMALL, np.int32)
    oracle = m46.gt_structure_labels(cn)
    original = oracle.copy()
    labels_a, objects_a = m42.cluster_nonstructure(P, before)
    labels_b, objects_b = m42.cluster_nonstructure(P, oracle)
    assert len(objects_a) == 1 and len(objects_b) == 2
    assert np.array_equal(oracle, original), "클러스터링이 입력 구조물 마스크를 바꾸면 안 된다"
    a = m46.evaluate(P, labels_a, before, cn, inst, names)
    b = m46.evaluate(P, labels_b, oracle, cn, inst, names)
    assert a["summary"]["total"] == b["summary"]["total"] == 2
    assert a["summary"]["ok"] == 0 and b["summary"]["ok"] == 2
    assert b["structure"]["structure_left_in_input"] == 0
    assert b["structure"]["furniture_removed_before_clustering"] == 0
    assert len(m46.compare_instances(a["instances"], b["instances"])) == 2
