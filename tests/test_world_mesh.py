"""Map and physics geometry must include independent object instances."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from world_mesh import load_world_mesh


def package(tmp_path):
    for name in ("tile", "desk"):
        folder = tmp_path / "models" / name
        folder.mkdir(parents=True)
        (folder / "model.sdf").write_text('''<sdf version="1.9"><model name="m"><link name="l">
        <visual name="v"><geometry><box><size>2 1 1</size></box></geometry></visual>
        <collision name="c"><pose>0 0 0.5 0 0 0</pose><geometry><box><size>1 1 1</size></box></geometry></collision>
        </link></model></sdf>''')
    (tmp_path / "tiles.json").write_text(json.dumps({"tiles": [
        {"model": "tile", "level": "1F", "bounds": [-1, -1, 1, 1]}]}))
    (tmp_path / "world.sdf").write_text('''<sdf version="1.9"><world name="w">
      <include><uri>model://tile</uri><name>tile</name></include>
      <include><uri>model://desk</uri><name>desk1</name><pose>10 0 0 0 0 1.5707963267948966</pose></include>
      <include><uri>model://desk</uri><name>desk2</name><pose>20 0 0 0 0 0</pose></include>
    </world></sdf>''')
    return tmp_path


def test_separate_and_repeated_objects_follow_world_pose(tmp_path):
    pkg = package(tmp_path)
    mesh = load_world_mesh(pkg)
    v = np.asarray(mesh.vertices)
    assert len(mesh.triangles) == 36
    desk = v[(v[:, 0] > 9) & (v[:, 0] < 11)]
    assert np.ptp(desk[:, 0]) == pytest.approx(1)
    assert np.ptp(desk[:, 1]) == pytest.approx(2)
    assert mesh.get_max_bound()[0] == pytest.approx(21)
    collision = load_world_mesh(pkg, "collision")
    assert collision.get_min_bound()[2] == pytest.approx(0)
    assert collision.get_max_bound()[2] == pytest.approx(1)


def test_nav2_keeps_object_outside_tile_bounds(tmp_path):
    m = importlib.import_module("40_nav2_map")
    vertices, triangles, _ = m.load_tiles(package(tmp_path))
    assert len(triangles) == 36
    assert vertices[:, 0].max() == pytest.approx(21)


def test_unresolved_pose_is_not_silently_ignored(tmp_path):
    pkg = package(tmp_path)
    path = pkg / "world.sdf"
    path.write_text(path.read_text().replace("<pose>", '<pose relative_to="other">', 1))
    with pytest.raises(ValueError, match="parent-relative"):
        load_world_mesh(pkg)
