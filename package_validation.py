"""Independent checks on final files, after hole filling, clipping and export."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


def obj_summary(path):
    vertices, faces, normals = [], 0, 0
    with Path(path).open() as f:
        for line in f:
            if line.startswith("v "):
                vertices.append([float(v) for v in line.split()[1:4]])
            elif line.startswith("vn "):
                normals += 1
            elif line.startswith("f "):
                faces += len(line.split()) - 3
    vertices = np.array(vertices)
    if not len(vertices) or faces <= 0 or not np.isfinite(vertices).all():
        raise ValueError(f"Empty or non-finite OBJ: {path}")
    return dict(triangles=faces, normals=normals, lo=vertices.min(axis=0), hi=vertices.max(axis=0))


def validate_package(pkg, visual_cap=1_000_000, collision_cap=100_000,
                     world_cap=30_000_000, texture_max=8192):
    pkg = Path(pkg)
    world = ET.parse(pkg / "world.sdf").getroot().find("world")
    manifest = json.loads((pkg / "tiles.json").read_text())
    if manifest.get("schema") != "world_tiles/v1" or set(manifest) - {"schema", "tiles"}:
        raise ValueError("Invalid world_tiles/v1 manifest")
    tiles = manifest["tiles"]
    for tile in tiles:
        if set(tile) - {"model", "level", "bounds", "sha256"}:
            raise ValueError("Extra fields in world_tiles/v1 tile; put costs in report.json")
    names, models, visual_total, collision_total = set(), {}, 0, 0
    for include in world.findall("include"):
        name, uri = include.findtext("name"), include.findtext("uri")
        if not name or name in names or not uri.startswith("model://"):
            raise ValueError("Invalid or duplicate world include")
        names.add(name)
        model_name = uri[len("model://"):]
        if model_name not in models:
            folder = pkg / "models" / model_name
            visual, collision = (obj_summary(folder / f"{kind}.obj") for kind in ("visual", "collision"))
            if visual["triangles"] > visual_cap or collision["triangles"] > collision_cap:
                raise ValueError(f"Final model {model_name} exceeds triangle budget")
            if collision["normals"] == 0:
                raise ValueError(f"Collision normals missing: {model_name}")
            maps = [line.split(maxsplit=1)[1] for line in (folder / "visual.mtl").read_text().splitlines()
                    if line.startswith("map_Kd ")]
            if not maps:
                raise ValueError(f"Missing texture reference: {model_name}")
            for texture in maps:
                with Image.open(folder / texture) as image:
                    if image.format != "JPEG" or max(image.size) > texture_max:
                        raise ValueError(f"Invalid texture budget/format: {model_name}/{texture}")
            models[model_name] = dict(visual=visual, collision=collision)
        visual_total += models[model_name]["visual"]["triangles"]
        collision_total += models[model_name]["collision"]["triangles"]
    if visual_total > world_cap:
        raise ValueError("Final world exceeds visual triangle budget (including object instances)")
    sizes = []
    for tile in tiles:
        name = tile["model"]
        if name not in models or name not in names:
            raise ValueError(f"Tile missing from world: {name}")
        bounds = np.array(tile["bounds"])
        for geometry in models[name].values():
            if (geometry["lo"][:2] < bounds[:2] - 1e-5).any() or (geometry["hi"][:2] > bounds[2:] + 1e-5).any():
                raise ValueError(f"Tile geometry exceeds declared bounds: {name}; "
                                 f"geometry={geometry['lo'][:2].tolist()}..{geometry['hi'][:2].tolist()}, "
                                 f"tile={bounds.tolist()}")
        sizes.append(bounds[2:] - bounds[:2])
    if not sizes or not np.allclose(sizes, sizes[0], atol=1e-7, rtol=1e-7):
        raise ValueError("Tiles are not equal-sized")
    targets = json.loads((pkg / "targets.json").read_text())
    if not set(targets["target_models"].values()).issubset(names):
        raise ValueError("A target model is not placed in the world")
    return dict(models=len(models), instances=len(names), tiles=len(tiles),
                visual_triangles=visual_total, collision_triangles=collision_total,
                equal_tile_size=np.asarray(sizes[0]).tolist(), passed=True)
