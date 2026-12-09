"""Small end-to-end export: volume filtering, confirmed targets and world poses."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
import open3d as o3d
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from world_mesh import load_world_mesh


@pytest.mark.parametrize("grid", [None, [3, 3]])
def test_small_objects_stay_in_world_and_explicit_target_survives_volume_filter(tmp_path, monkeypatch, grid):
    module = importlib.import_module("52_optimize_world")
    monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    folder = tmp_path / "scene"
    folder.mkdir()
    x, y = np.meshgrid(np.arange(0.025, 4, 0.05), np.arange(0.025, 2, 0.05))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.normals = o3d.utility.Vector3dVector(np.tile([0., 0, 1], (len(points), 1)))
    labels = [np.full(len(points), -1)]
    o3d.utility.random.seed(0)
    for i, (size, origin) in enumerate([((0.2, 0.2, 0.3), (0.3, 0.3, 0)),
                                       ((0.25, 0.25, 0.3), (1.2, 0.3, 0)),
                                       ((1.2, 0.8, 0.8), (2.3, 0.6, 0))]):
        mesh = o3d.geometry.TriangleMesh.create_box(*size).translate(origin)
        mesh.compute_triangle_normals()
        sample = mesh.sample_points_uniformly(800, use_triangle_normal=True)
        cloud += sample
        labels.append(np.full(len(sample.points), i))
    cloud.paint_uniform_color([0.6, 0.6, 0.6])
    o3d.io.write_point_cloud(str(folder / "normals.ply"), cloud)
    np.savez(folder / "objects.npz", labels=np.concatenate(labels))
    (folder / "inspect.json").write_text('{"voxel":0.03}')
    targets = tmp_path / "targets.json"
    targets.write_text('{"0":{"class":"table","label":1}}')
    args = SimpleNamespace(name="scene", out=folder / "compact.v1", overwrite=False,
        labels=None, targets=targets, openings=None, target_size=[1.2, 0.7, 0.75],
        volume_factor=1., protect_desks=False, infer_object_tops=False, plane_cell=0.05,
        visual_error=0.008, collision_error=0.015, object_hole_radius=0.15, threads=1,
        visual_cap=1_000_000, collision_cap=100_000, world_cap=30_000_000,
        max_tile_size=None, texel_size=0.05, texture_max=1024, zip_max_mb=10, grid=grid)
    report = module.build(args)
    if grid:
        assert report["grid"] == grid
        assert len(report["tiles"]) == 9
    objects = {row["id"]: row for row in report["objects"]}
    assert objects[0]["separate"] and objects[0]["confirmed_target"]
    assert not objects[1]["separate"]
    assert objects[2]["separate"] and not objects[2]["confirmed_target"]
    target_map = json.loads((args.out / "targets.json").read_text())
    assert target_map["target_models"] == {"0": "f1_obj_000"}
    # Actual packaged geometry retains the background object at its world pose.
    mesh = load_world_mesh(args.out, "collision")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rays = o3d.core.Tensor([[1.325, 0.425, 0.6, 0, 0, -1], [2.9, 1., 1.1, 0, 0, -1]], dtype=o3d.core.float32)
    height = np.array([0.6, 1.1]) - scene.cast_rays(rays)["t_hit"].numpy()
    np.testing.assert_allclose(height, [0.3, 0.8], atol=0.05)
    with zipfile.ZipFile(args.out.parent / (args.out.name + ".zip")) as archive:
        assert archive.read("report.json") == (args.out / "report.json").read_bytes()
