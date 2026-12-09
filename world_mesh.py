"""Load the geometry actually placed in a package, including object poses.

Shared by map generation and collision checks. Never infer world contents from
tiles.json: that file describes tile boundaries, not all model instances.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import numpy as np
import open3d as o3d


def pose_matrix(node):
    pose = node.find("pose")
    if pose is None:
        return np.eye(4)
    if pose.get("relative_to") or pose.get("rotation_format", "euler_rpy") != "euler_rpy":
        raise ValueError("Only parent-relative Euler SDF poses are supported")
    values = np.fromstring(pose.text or "", sep=" ")
    if len(values) != 6:
        raise ValueError("SDF pose must contain x y z roll pitch yaw")
    angles = values[3:]
    if pose.get("degrees", "false") == "true":
        angles = np.deg2rad(angles)
    # SDF uses extrinsic roll/pitch/yaw: Rz(yaw) @ Ry(pitch) @ Rx(roll).
    r, p, y = angles
    rx = o3d.geometry.get_rotation_matrix_from_axis_angle([r, 0, 0])
    ry = o3d.geometry.get_rotation_matrix_from_axis_angle([0, p, 0])
    rz = o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, y])
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rz @ ry @ rx, values[:3]
    return out


def resolve_uri(uri, pkg, base):
    if uri.startswith("model://"):
        return pkg / "models" / uri[len("model://"):]
    if uri.startswith("file://"):
        return Path(uri[len("file://"):])
    return base / uri


def geometry_mesh(geometry, pkg, base):
    if geometry is None:
        raise ValueError("Missing SDF geometry")
    mesh_node = geometry.find("mesh")
    if mesh_node is not None:
        path = resolve_uri(mesh_node.findtext("uri", ""), pkg, base)
        if not path.is_file():
            raise FileNotFoundError(path)
        mesh = o3d.io.read_triangle_mesh(str(path))
        if not len(mesh.triangles):
            raise ValueError(f"Empty mesh: {path}")
        scale = np.fromstring(mesh_node.findtext("scale", "1 1 1"), sep=" ")
        if len(scale) != 3 or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError(f"Invalid mesh scale: {scale}")
        mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) * scale)
        return mesh
    box = geometry.find("box")
    if box is not None:
        size = np.fromstring(box.findtext("size", ""), sep=" ")
        return o3d.geometry.TriangleMesh.create_box(*size).translate(-size / 2)
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        return o3d.geometry.TriangleMesh.create_cylinder(
            float(cylinder.findtext("radius")), float(cylinder.findtext("length")))
    sphere = geometry.find("sphere")
    if sphere is not None:
        return o3d.geometry.TriangleMesh.create_sphere(float(sphere.findtext("radius")))
    raise ValueError(f"Unsupported SDF geometry: {[c.tag for c in geometry]}")


def load_world_mesh(pkg, kind="visual"):
    """Return world-space geometry, including repeated instances and primitives."""
    if kind not in ("visual", "collision"):
        raise ValueError(kind)
    pkg = Path(pkg)
    world = ET.parse(pkg / "world.sdf").getroot().find("world")
    if world is None:
        raise ValueError("Package must contain an SDF world")
    merged = o3d.geometry.TriangleMesh()

    def add_model(model, transform, base):
        transform = transform @ pose_matrix(model)
        for link in model.findall("link"):
            for element in link.findall(kind):
                mesh = geometry_mesh(element.find("geometry"), pkg, base)
                merged.__iadd__(mesh.transform(transform @ pose_matrix(link) @ pose_matrix(element)))
        for child in model.findall("model"):
            add_model(child, transform, base)

    for include in world.findall("include"):
        model_path = resolve_uri(include.findtext("uri", ""), pkg, pkg)
        if model_path.is_dir():
            config_path = model_path / "model.config"
            sdf_name = ET.parse(config_path).getroot().findtext("sdf", "model.sdf") if config_path.exists() else "model.sdf"
            model_path = model_path / sdf_name
        model = ET.parse(model_path).getroot().find("model")
        if model is None:
            raise ValueError(f"Missing model in {model_path}")
        add_model(model, pose_matrix(include), model_path.parent)
    for model in world.findall("model"):
        add_model(model, np.eye(4), pkg)
    if not len(merged.triangles):
        raise ValueError(f"No {kind} geometry in {pkg}")
    merged.compute_vertex_normals()
    return merged


def tile_metadata(pkg):
    return json.loads((Path(pkg) / "tiles.json").read_text())["tiles"]
