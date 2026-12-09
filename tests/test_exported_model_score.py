"""The exported score must follow actual poses, background and missing geometry."""
import importlib
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_world_mesh import package


def test_world_pose_and_background_change_actual_assignments(tmp_path):
    score = importlib.import_module('55_score_exported_models')
    pkg = package(tmp_path)
    meshes = score.read_instances(pkg, 'visual')
    points = np.array([[10., 1., 0.], [21., 0., 0.], [1., 0., 0.], [40., 0., 0.]])
    assigned, distance = score.surface_assignment(meshes, points, {'desk1': 5, 'desk2': 6}, .05)
    assert assigned.tolist() == [5, 6, -1, -1]
    assert np.all(distance[:3] < 1e-6)
    assert distance[3] > 1
    del meshes['desk1']
    assigned, _ = score.surface_assignment(meshes, points, {'desk1': 5, 'desk2': 6}, .05)
    assert assigned[0] == -1
