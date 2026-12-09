"""Bake source point colors onto simplified geometry at a metric texel density.

Unlike vertex-color interpolation, two triangles can retain a detailed wall.
Each face receives a padded planar chart; charts are packed into one JPEG.
"""
from dataclasses import dataclass
import importlib
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree

m34 = importlib.import_module("34_export")


class AtlasTooLarge(ValueError):
    pass


@dataclass
class Charts:
    size: int
    positions: np.ndarray
    dimensions: np.ndarray
    origins: np.ndarray
    u: np.ndarray
    v: np.ndarray
    length: np.ndarray
    along: np.ndarray
    height: np.ndarray


def plan_atlas(mesh, texel_size=0.01, max_px=8192):
    if texel_size <= 0 or max_px < 16 or max_px > 8192:
        raise ValueError("texel_size must be positive and max_px in [16,8192]")
    vertices, triangles = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if not len(triangles):
        raise ValueError("Cannot texture an empty mesh")
    xyz = vertices[triangles]
    delta = xyz[:, 1] - xyz[:, 0]
    length = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(length[:, None], 1e-12)
    normal = np.cross(delta, xyz[:, 2] - xyz[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-12)
    v = np.cross(normal, u)
    along = np.einsum("ij,ij->i", xyz[:, 2] - xyz[:, 0], u)
    height = np.einsum("ij,ij->i", xyz[:, 2] - xyz[:, 0], v)
    xmin = np.minimum(0, along)
    xmax = np.maximum(length, along)
    origins = xyz[:, 0] + xmin[:, None] * u
    dims = np.c_[np.ceil((xmax - xmin) / texel_size), np.ceil(height / texel_size)].astype(int) + 4
    dims = np.maximum(dims, 4)
    if dims.max() > max_px:
        raise AtlasTooLarge("A face exceeds texture dimensions; split its spatial tile")
    order = np.lexsort((-dims[:, 0], -dims[:, 1]))
    sizes = [2**n for n in range(4, 14) if 2**n <= max_px]
    if max_px not in sizes:
        sizes.append(max_px)
    for size in sizes:
        if dims.max() > size or np.prod(dims, axis=1).sum() > size * size:
            continue
        positions = np.zeros((len(dims), 2), int)
        x = y = row_height = 0
        for k in order:
            w, h = dims[k]
            if x + w > size:
                x, y, row_height = 0, y + row_height, 0
            if y + h > size:
                break
            positions[k] = [x, y]
            x += w
            row_height = max(row_height, h)
        else:
            return Charts(size, positions, dims, origins, u, v, length, along, height)
    raise AtlasTooLarge("Texture density does not fit the atlas; refine the spatial grid")


class SourceColors:
    def __init__(self, points, colors, workers=4):
        self.tree = cKDTree(points)
        self.colors = np.clip(colors, 0, 1)
        self.workers = workers
        self.constant = (self.colors[0] * 255).astype(np.uint8) if np.ptp(self.colors, axis=0).max() < 1e-8 else None

    def sample(self, positions):
        if self.constant is not None:
            return np.broadcast_to(self.constant, (len(positions), 3)).copy()
        # Tiny face charts are common. Spawning a worker pool for each handful
        # of texels is much slower than the actual nearest-neighbor query.
        workers = self.workers if len(positions) >= 16384 else 1
        _, ids = self.tree.query(positions, workers=workers)
        return (self.colors[ids] * 255).astype(np.uint8)


def bake(mesh, source, charts, texel_size):
    image = np.zeros((charts.size, charts.size, 3), np.uint8)
    xyz = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
    uv = np.empty((len(xyz), 3, 2))
    for k, (origin, (x, y), (w, h)) in enumerate(zip(charts.origins, charts.positions, charts.dimensions)):
        # Chunk long charts to bound texture-baking memory.
        for start in range(0, h, max(1, 200000 // w)):
            end = min(h, start + max(1, 200000 // w))
            px, py = np.meshgrid((np.arange(w) - 2 + 0.5) * texel_size,
                                 (np.arange(start, end) - 2 + 0.5) * texel_size)
            positions = origin + px[..., None] * charts.u[k] + py[..., None] * charts.v[k]
            # Pad with the nearest barycentric point on this face, not a neighbor.
            rel = positions.reshape(-1, 3) - xyz[k, 0]
            b2 = (rel @ charts.v[k]) / max(charts.height[k], 1e-12)
            b1 = ((rel @ charts.u[k]) - b2 * charts.along[k]) / max(charts.length[k], 1e-12)
            bary = np.maximum(np.c_[1 - b1 - b2, b1, b2], 0)
            bary /= np.maximum(bary.sum(axis=1)[:, None], 1e-12)
            positions = bary @ xyz[k]
            image[y + start:y + end, x:x + w] = source.sample(positions).reshape(end - start, w, 3)
        rel = xyz[k] - origin
        local = np.c_[rel @ charts.u[k], rel @ charts.v[k]] / texel_size + 2
        uv[k, :, 0] = (x + local[:, 0]) / charts.size
        uv[k, :, 1] = 1 - (y + local[:, 1]) / charts.size
    return image, uv


def write_obj_precise(path, mesh):
    """Keep shared tile coordinates intact across Open3D's text OBJ export.

    Open3D writes positions with limited significant digits. At room-scale
    coordinates that can move a clipped boundary by tens of micrometers. Keep
    its UV/normal/index layout and replace vertex records with full precision.
    """
    path = Path(path)
    if not o3d.io.write_triangle_mesh(str(path), mesh, write_vertex_colors=False):
        raise IOError(f"Could not write {path}")
    vertices = np.asarray(mesh.vertices)
    temporary = path.with_suffix(".precise")
    i = 0
    try:
        with path.open() as source, temporary.open("w") as output:
            for line in source:
                if line.startswith("v "):
                    if i >= len(vertices):
                        raise ValueError("OBJ vertex count differs from source mesh")
                    line = "v " + " ".join(f"{v:.17g}" for v in vertices[i]) + "\n"
                    i += 1
                output.write(line)
        if i != len(vertices):
            raise ValueError("OBJ vertex count differs from source mesh")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_model(folder, name, visual, collision, source, texel_size=0.01, max_px=8192, charts=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    charts = charts or plan_atlas(visual, texel_size, max_px)
    texture, uv = bake(visual, source, charts, texel_size)
    textured = o3d.geometry.TriangleMesh(visual)
    textured.compute_vertex_normals()
    textured.triangle_normals = o3d.utility.Vector3dVector()
    textured.triangle_uvs = o3d.utility.Vector2dVector(uv.reshape(-1, 2))
    textured.triangle_material_ids = o3d.utility.IntVector(np.zeros(len(visual.triangles), np.int32))
    textured.textures = [o3d.geometry.Image(texture)]
    write_obj_precise(folder / "visual.obj", textured)
    texture_name = f"texture_{name}.jpg"
    Image.fromarray(texture).save(folder / texture_name, quality=90)
    # texture.jpg is a compatibility alias; MTL always uses a unique name.
    import shutil
    shutil.copyfile(folder / texture_name, folder / "texture.jpg")
    mtl = folder / "visual.mtl"
    mtl.write_text(mtl.read_text().replace("visual_0.png", texture_name))
    (folder / "visual_0.png").unlink(missing_ok=True)
    collision = o3d.geometry.TriangleMesh(collision)
    collision.compute_vertex_normals()
    collision.vertex_colors = o3d.utility.Vector3dVector()
    collision.triangle_normals = o3d.utility.Vector3dVector()
    write_obj_precise(folder / "collision.obj", collision)
    (folder / "model.sdf").write_text(m34.SDF.format(name=name))
    (folder / "model.config").write_text(m34.MODEL_CONFIG.replace("scene.sdf", "model.sdf").format(name=name))
    return charts.size
