"""Reject invalid exported files instead of trusting pre-export counters."""
import json
import sys
from pathlib import Path

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from package_validation import validate_package


@pytest.fixture
def package(tmp_path):
    model = tmp_path / "models" / "tile"
    model.mkdir(parents=True)
    obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\nf 1//1 3//1 4//1\n"
    for kind in ("visual", "collision"):
        (model / f"{kind}.obj").write_text(obj)
    (model / "visual.mtl").write_text("newmtl surface\nmap_Kd texture.jpg\n")
    Image.new("RGB", (16, 16)).save(model / "texture.jpg")
    (tmp_path / "world.sdf").write_text('<sdf><world name="w"><include><uri>model://tile</uri>'
        '<name>tile</name></include><include><uri>model://tile</uri><name>copy</name></include></world></sdf>')
    (tmp_path / "tiles.json").write_text(json.dumps({"schema": "world_tiles/v1", "tiles": [{"model": "tile", "bounds": [0, 0, 1, 1]}]}))
    (tmp_path / "targets.json").write_text(json.dumps({"target_models": {"3": "copy"}}))
    return tmp_path


def test_world_budget_counts_repeated_model_instances(package):
    result = validate_package(package)
    assert result["instances"] == 2 and result["visual_triangles"] == 4
    with pytest.raises(ValueError, match="including object instances"):
        validate_package(package, world_cap=3)
    with pytest.raises(ValueError, match="triangle budget"):
        validate_package(package, collision_cap=1)


def test_tile_manifest_rejects_metrics_disallowed_by_importer(package):
    path = package / "tiles.json"
    manifest = json.loads(path.read_text())
    manifest["tiles"][0]["visual_triangles"] = 2
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Extra fields"):
        validate_package(package)


def test_exported_collision_must_have_normals(package):
    path = package / "models/tile/collision.obj"
    path.write_text(path.read_text().replace("vn 0 0 1\n", ""))
    with pytest.raises(ValueError, match="normals missing"):
        validate_package(package)


def test_final_tile_bounds_and_real_texture_format_are_checked(package):
    path = package / "models/tile/visual.obj"
    original = path.read_text()
    path.write_text(original.replace("v 1 1 0", "v 2 1 0"))
    with pytest.raises(ValueError, match="declared bounds"):
        validate_package(package)
    path.write_text(original)
    Image.new("RGB", (16, 16)).save(package / "models/tile/texture.jpg", format="PNG")
    with pytest.raises(ValueError, match="texture budget/format"):
        validate_package(package)
