"""The validator must retain large geometry beyond PyBullet's array limit."""
import importlib
from pathlib import Path
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_large_collision_mesh_has_support_on_both_sides_of_part_boundaries():
    n = 301
    x, y = np.meshgrid(np.linspace(0, 3, n), np.linspace(0, 3, n))
    vertices = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    triangles = np.vstack([np.c_[a, a + 1, a + n], np.c_[a + 1, a + n + 1, a + n]])
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles))
    result = importlib.import_module("53_check_optimized").physics(mesh, np.array([[0.5, 0.5], [1.5, 1.5], [2.5, 2.5]]), seconds=0.5)
    assert result["collision_parts"] == 4
    assert result["missing_support"] == result["fell_below_floor"] == 0
