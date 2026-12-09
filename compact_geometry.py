"""Geometry for compact scan worlds: planar structure and equal budget grids.

All operations use world coordinates. Meshes are cut only after simplification
and hole repair so adjacent tiles share the same original surface.
"""
from dataclasses import dataclass
import importlib

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.signal import find_peaks

m34 = importlib.import_module("34_export")
m38 = importlib.import_module("38_tiles")


@dataclass
class GeometryOptions:
    plane_tolerance: float = 0.035
    plane_cell: float = 0.05
    floor_fill_distance: float = 2.0
    visual_error: float = 0.008
    collision_error: float = 0.015
    object_hole_radius: float = 0.15
    threads: int = 4


def mesh_from_arrays(vertices, triangles, colors=None):
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(vertices)),
                                    o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32)))
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        np.full((len(vertices), 3), 0.65) if colors is None else np.asarray(colors))
    mesh.compute_vertex_normals()
    return mesh


def horizontal_box(points):
    """Minimum-area XY box and observed height; deterministic even for flat scans.

    The volume is an *observed bounding volume*, not material volume. Target
    protection is separate because a partially observed desk can be nearly flat.
    """
    p = np.asarray(points)
    xy = np.unique(p[:, :2], axis=0)
    try:
        hull = xy[ConvexHull(xy).vertices]
        edges = np.roll(hull, -1, axis=0) - hull
        angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2))
    except QhullError:
        angles = np.array([0.0])
    best = None
    for angle in angles:
        axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        local = xy @ axes.T
        lo, hi = local.min(axis=0), local.max(axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = area, hi - lo, angle
    size = np.r_[best[1], np.ptp(p[:, 2])]
    return dict(size=size.tolist(), yaw=float(best[2]), volume=float(np.prod(size)))


def desk_candidate(points, normals):
    """Geometric candidate, never a ground-truth semantic label."""
    good = (np.abs(normals[:, 2]) > 0.85) & (points[:, 2] > 0.55) & (points[:, 2] < 1.15)
    p = points[good]
    if len(p) < 20:
        return False
    bins = np.floor(p[:, 2] / 0.05).astype(int)
    for b in np.unique(bins):
        top = p[(bins == b) | (bins == b + 1)]
        if len(top) < 20:
            continue
        cells = np.unique(np.floor(top[:, :2] / 0.05).astype(int), axis=0)
        box = horizontal_box(top)
        a, b2 = sorted(box["size"][:2])
        if a >= 0.35 and b2 >= 0.55 and len(cells) * 0.05**2 >= 0.15:
            return True
    return False


def object_policy(points, normals, min_volume, protect_desks=True, confirmed=False):
    """Shared export decision; selecting a cluster does not split or merge it."""
    box = horizontal_box(points)
    candidate = bool(protect_desks and desk_candidate(points, normals))
    return dict(observed_box=box, desk_candidate=candidate, confirmed_target=bool(confirmed),
                separate=bool(box["volume"] + 1e-9 >= min_volume or confirmed or candidate))


def infer_top_caps(pcd, mesh, exclusions=()):
    """Infer missing horizontal lids from the upper rims of compact components.

    This does not convexify a whole object: only horizontal faces are added,
    leaving the air below a table and between its legs intact. Long narrow pipes
    are excluded. Explicit opening boxes suppress overlapping inferred caps.
    Heights are estimated from column maxima, not a category's canonical height.
    """
    P, N = np.asarray(pcd.points), np.asarray(pcd.normals)
    if len(P) < 40:
        return o3d.geometry.TriangleMesh(), []
    cells, inverse = np.unique(np.floor(P[:, :2] / 0.08).astype(int), axis=0, return_inverse=True)
    maximum = np.full(len(cells), -np.inf)
    np.maximum.at(maximum, inverse, P[:, 2])
    bins = np.arange(0, max(P[:, 2].max(), 0) + 0.15, 0.05)
    if len(bins) < 3:
        return o3d.geometry.TriangleMesh(), []
    hist, _ = np.histogram(maximum, bins)
    peaks, _ = find_peaks(hist, distance=3, prominence=max(3, hist.max() * 0.08))
    heights = []
    for i in peaks:
        z = maximum[(maximum >= bins[i] - 0.025) & (maximum < bins[i + 1] + 0.025)]
        if len(z):
            heights.append(float(np.percentile(z, 90)))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    result, info = o3d.geometry.TriangleMesh(), []
    for height in sorted(heights, reverse=True):
        if height < 0.20:
            continue
        rim_ids = np.flatnonzero((P[:, 2] >= height - 0.07) & (P[:, 2] <= height + 0.02)
                                  & (maximum[inverse] >= height - 0.08)
                                  & (maximum[inverse] <= height + 0.03))
        rim = P[rim_ids]
        flat = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.c_[rim[:, :2], np.zeros(len(rim))]))
        groups = np.asarray(flat.cluster_dbscan(eps=0.13, min_points=4))
        for group in np.unique(groups[groups >= 0]):
            xy = rim[groups == group, :2]
            if len(xy) < 20:
                continue
            box = horizontal_box(np.c_[xy, np.zeros(len(xy))])
            short, long = sorted(box["size"][:2])
            if short < 0.15 or long / short > 8:
                continue
            try:
                hull = ConvexHull(xy)
            except QhullError:
                continue
            if hull.volume < 0.035:
                continue
            polygon = xy[hull.vertices]
            method = "convex_rim"
            # Three visible edges of a rectangular solid often leave a triangular
            # hull. Complete a rectangle only for a desk candidate or a rim with
            # predominantly vertical side normals, and record the inference.
            rim_normals = N[rim_ids[groups == group]]
            rectangular = (desk_candidate(P, N) or np.mean(np.abs(rim_normals[:, 2]) < 0.35) >= 0.65)
            if rectangular and hull.volume / max(short * long, 1e-12) >= 0.45:
                yaw = box["yaw"]
                axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
                local = xy @ axes.T
                low, high = np.percentile(local, [1, 99], axis=0)
                polygon = np.array([[low[0], low[1]], [high[0], low[1]],
                                    [high[0], high[1]], [low[0], high[1]]]) @ axes
                method = "rectangular_rim"
            center = polygon.mean(axis=0)
            vertices = np.c_[np.vstack([center, polygon]), np.full(len(polygon) + 1, height)]
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            if any(np.all(hi >= np.asarray(b[:3])) and np.all(lo <= np.asarray(b[3:])) for b in exclusions):
                continue
            triangles = [[0, i + 1, (i + 1) % len(polygon) + 1] for i in range(len(polygon))]
            cap = mesh_from_arrays(vertices, triangles)
            sample = np.asarray(cap.sample_points_uniformly(300).points)
            distance = scene.compute_distance(o3d.core.Tensor(sample, dtype=o3d.core.float32)).numpy()
            if (distance <= 0.015).mean() >= 0.95:
                continue
            result += cap
            info.append(dict(height_m=height, area_m2=float(cap.get_surface_area()), method=method,
                             previously_unsupported=float((distance > 0.015).mean()), inferred=True))
    return result, info


def mask_rectangles(mask):
    """Merge identical row runs into rectangles without changing occupied cells."""
    active, rectangles = {}, []
    for i in range(mask.shape[0] + 1):
        row = mask[i] if i < mask.shape[0] else np.zeros(mask.shape[1], bool)
        changes = np.flatnonzero(np.diff(np.r_[False, row, False]))
        runs = {tuple(pair) for pair in changes.reshape(-1, 2)}
        for run in list(active):
            if run not in runs:
                rectangles.append((active.pop(run), run[0], i, run[1]))
        for run in runs:
            active.setdefault(run, i)
    return rectangles


def complete_mask(mask, kind, cell, fill_distance=2.0):
    """Repair scan gaps; ground-connected wall openings stay open."""
    pad = max(2, int(np.ceil(0.15 / cell)))
    padded = np.pad(mask, pad)
    closed = ndimage.binary_closing(padded, iterations=pad)
    closed = closed[pad:-pad, pad:-pad] | mask
    filled = ndimage.binary_fill_holes(closed)
    distance = ndimage.distance_transform_edt(~mask) * cell
    out = closed | (filled & (distance <= fill_distance))
    if kind == "wall":
        # Rows are horizontal position, columns are height from floor z=0.
        # A doorway's first surface is its lintel (>1 m), so it is not extended.
        for i, row in enumerate(out):
            hits = np.flatnonzero(row)
            if len(hits) >= 3 and 0 < hits[0] * cell <= 1.0:
                out[i, :hits[0]] = True
    return out


def planar_surface(points, normal, offset, kind, options, exclusions=(), footprint_points=None):
    """Rasterize only the supported footprint, repair it, merge into flat quads."""
    normal = normal / np.linalg.norm(normal)
    if kind == "wall":
        u = np.cross([0, 0, 1], normal)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        if v[2] < 0:
            u, v = -u, -v
    else:
        u = np.cross([0, 1, 0], normal)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
    origin = -offset * normal
    q = (points - origin) @ np.stack([u, v]).T
    cell = options.plane_cell
    footprint = None
    if footprint_points is not None:
        footprint = (footprint_points - origin) @ np.stack([u, v]).T
    lo = np.floor((q if footprint is None else np.vstack([q, footprint])).min(axis=0) / cell).astype(int)
    hi = np.floor((q if footprint is None else np.vstack([q, footprint])).max(axis=0) / cell).astype(int) + 1
    if kind == "wall":
        lo[1] = int(np.floor(-origin[2] / (v[2] * cell)))
    shape = tuple(hi - lo)
    if max(shape) > 20000 or np.prod(shape) > 20_000_000:
        raise ValueError("Plane footprint too large; process one floor or increase --plane-cell")
    ij = np.floor(q / cell).astype(int) - lo
    mask = np.zeros(shape, bool)
    mask[ij[:, 0], ij[:, 1]] = True
    out = complete_mask(mask, kind, cell, options.floor_fill_distance)
    if kind == "floor" and footprint is not None:
        # A desk against a wall makes an *open* gap in the observed floor mask.
        # Project scene support before closing the footprint, then restrict fill
        # to cells near measured floor. This also covers occlusions at room edges.
        fi = np.floor(footprint / cell).astype(int) - lo
        support = mask.copy()
        support[fi[:, 0], fi[:, 1]] = True
        pad = max(2, int(np.ceil(0.15 / cell)))
        support = np.pad(support, pad)
        support = ndimage.binary_fill_holes(ndimage.binary_closing(support, iterations=pad))
        support = support[pad:-pad, pad:-pad]
        near_floor = ndimage.distance_transform_edt(~mask) * cell <= options.floor_fill_distance
        out |= support & near_floor
    # Explicit real openings override inferred hole filling.
    if exclusions:
        ij_all = np.argwhere(out)
        xyz = origin + ((ij_all[:, 0] + lo[0] + 0.5) * cell)[:, None] * u + \
            ((ij_all[:, 1] + lo[1] + 0.5) * cell)[:, None] * v
        for bounds in exclusions:
            inside = ((xyz >= np.asarray(bounds[:3])) & (xyz <= np.asarray(bounds[3:]))).all(axis=1)
            out[tuple(ij_all[inside].T)] = False
    rectangles = mask_rectangles(out)
    vertices, triangles = [], []
    for a, b, c, d in rectangles:
        local = (np.array([[a, b], [c, b], [c, d], [a, d]]) + lo) * cell
        xyz = origin + local[:, :1] * u + local[:, 1:] * v
        k = len(vertices)
        vertices.extend(xyz)
        triangles.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]])
    return mesh_from_arrays(vertices, triangles), dict(
        kind=kind, input_points=len(points), rectangles=len(rectangles),
        observed_area=float(mask.sum() * cell**2), added_area=float((out & ~mask).sum() * cell**2),
        plane=[*normal.tolist(), float(offset)])


def build_structure(pcd, labels, options, exclusions=()):
    """Fit structural labels only; retain unsupported/non-planar points as residual."""
    P, N = np.asarray(pcd.points), np.asarray(pcd.normals)
    consumed = np.zeros(len(P), bool)
    merged, report = o3d.geometry.TriangleMesh(), []
    for label, kind in [(-1, "floor"), (-2, "wall"), (-3, "ceiling")]:
        remaining = np.flatnonzero(labels == label)
        for _ in range(100):
            if len(remaining) < 100:
                break
            cloud = pcd.select_by_index(remaining).voxel_down_sample(0.05)
            if len(cloud.points) < 50:
                break
            plane, _ = cloud.segment_plane(distance_threshold=options.plane_tolerance,
                                            ransac_n=3, num_iterations=300)
            normal, d = np.asarray(plane[:3]), plane[3]
            dist = np.abs(P[remaining] @ normal + d)
            selected = (dist <= options.plane_tolerance) & (np.abs(N[remaining] @ normal) > 0.7)
            ids = remaining[selected]
            if len(ids) < 100:
                break
            # A mislabeled sloping/curved surface is left for mesh reconstruction.
            horizontal = abs(normal[2]) > 0.97
            vertical = abs(normal[2]) < 0.08
            if (kind == "wall" and not vertical) or (kind != "wall" and not horizontal):
                remaining = remaining[~selected]
                continue
            if kind == "floor":
                # A small noisy band beside the dominant floor must not seed a
                # second plane whose occlusion fill covers the entire room.
                # Consolidate the thin floor layer before fitting another level.
                selected = dist <= 2 * options.plane_tolerance
                ids = remaining[selected]
            desired = np.mean(N[ids], axis=0)
            if (kind == "floor" and normal[2] < 0) or (kind != "floor" and normal @ desired < 0):
                normal, d = -normal, -d
            if kind == "floor":
                # Keep the fitted height; never add a support box below the world.
                pass
            footprint = P[(P[:, 2] >= -0.05) & (P[:, 2] <= 4.0)] if kind == "floor" else None
            surface, info = planar_surface(P[ids], normal, d, kind, options, exclusions, footprint)
            if surface.get_surface_area() < 0.5:
                remaining = remaining[~selected]
                continue
            merged += surface
            consumed[ids] = True
            report.append(info)
            remaining = remaining[~selected]
    if len(merged.triangles):
        # Raster boundaries can overshoot a real floor/wall by one cell. Snap
        # only this narrow fringe to fitted exterior planes. Interior partitions
        # have scan points on both sides and must never clip the whole building.
        vertices = np.asarray(merged.vertices).copy()
        floor_vertices = np.zeros(len(vertices), bool)
        for floor in (item for item in report if item["kind"] == "floor"):
            plane = np.asarray(floor["plane"])
            floor_vertices |= np.abs(vertices @ plane[:3] + plane[3]) < 1e-6
        probe = P[np.linspace(0, len(P) - 1, min(len(P), 50000), dtype=int)]
        for info in report:
            plane = np.asarray(info["plane"])
            signed = probe @ plane[:3] + plane[3]
            sign = 1 if np.median(signed) >= 0 else -1
            if np.mean(sign * signed >= -options.plane_tolerance) < 0.995:
                continue
            d = vertices @ plane[:3] + plane[3]
            fringe = (sign * d < 0) & (sign * d >= -2 * options.plane_cell)
            if info["kind"] != "floor":
                # The raster footprint includes measured floor points just
                # outside a fitted wall. Do not trim their physical support.
                fringe &= ~floor_vertices
            vertices[fringe] -= d[fringe, None] * plane[:3]
            info["exterior_fringe_vertices_snapped"] = int(fringe.sum())
        merged.vertices = o3d.utility.Vector3dVector(vertices)
        merged.remove_duplicated_vertices()
        merged.remove_degenerate_triangles()
        merged.remove_duplicated_triangles()
        merged.remove_unreferenced_vertices()
        merged.compute_vertex_normals()
        # Bad point normals should not cause a second noisy mesh on a surface
        # already represented by a plane. Keep non-structural small parts intact.
        residual = np.flatnonzero(np.isin(labels, [-1, -2, -3]) & ~consumed)
        if len(residual):
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(merged))
            distance = scene.compute_distance(o3d.core.Tensor(P[residual], dtype=o3d.core.float32)).numpy()
            consumed[residual[distance <= options.plane_tolerance]] = True
    return merged, consumed, report


def simplify_with_error(mesh, tolerance, samples=10000):
    """Choose a light mesh while measuring error against the original surface."""
    if len(mesh.triangles) <= 24:
        return o3d.geometry.TriangleMesh(mesh)
    sample = np.asarray(mesh.sample_points_uniformly(min(samples, len(mesh.triangles) * 3)).points)
    original_scene = o3d.t.geometry.RaycastingScene()
    original_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    lo, hi = mesh.get_min_bound(), mesh.get_max_bound()
    best = mesh
    for n in [int(len(mesh.triangles) / 2**k) for k in range(1, 12)]:
        if n < 12:
            break
        candidate = mesh.simplify_quadric_decimation(n)
        candidate.remove_degenerate_triangles()
        candidate.remove_unreferenced_vertices()
        if len(candidate.triangles) < 4:
            break
        cv = np.asarray(candidate.vertices)
        if not np.isfinite(cv).all() or (cv < lo - tolerance).any() or (cv > hi + tolerance).any():
            break
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(candidate))
        error = scene.compute_distance(o3d.core.Tensor(sample, dtype=o3d.core.float32)).numpy()
        if np.percentile(error, 99) > tolerance:
            break
        reverse = np.asarray(candidate.sample_points_uniformly(min(samples, len(candidate.triangles) * 3)).points)
        reverse_error = original_scene.compute_distance(o3d.core.Tensor(reverse, dtype=o3d.core.float32)).numpy()
        if np.percentile(reverse_error, 99) > tolerance:
            break
        best = candidate
    best.compute_vertex_normals()
    return best


def reconstruct_points(pcd, voxel, options):
    """Conservative residual reconstruction; small scan holes are capped before cuts."""
    if len(pcd.points) < 12:
        return o3d.geometry.TriangleMesh(), o3d.geometry.TriangleMesh()
    extent = float(np.max(pcd.get_max_bound() - pcd.get_min_bound()))
    depth = int(np.clip(round(np.log2(max(extent * 1.1 / voxel, 1))), 5, 10))
    raw, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, n_threads=options.threads)
    raw.remove_vertices_by_mask(np.asarray(density) < np.quantile(density, 0.01))
    rv = np.asarray(raw.vertices)
    pad = max(2 * voxel, 0.05)
    invalid = ~np.isfinite(rv).all(axis=1) | (rv < pcd.get_min_bound() - pad).any(axis=1) | (rv > pcd.get_max_bound() + pad).any(axis=1)
    raw.remove_vertices_by_mask(invalid)
    if not len(raw.triangles):
        return raw, o3d.geometry.TriangleMesh(raw)
    cleaned, _ = m34.clean(raw, np.asarray(pcd.points), voxel, min_piece=10)
    if not len(cleaned.triangles):
        return cleaned, o3d.geometry.TriangleMesh(cleaned)
    # Filling a small local boundary does not turn the entire object into its hull.
    if options.object_hole_radius > 0:
        hole_input = o3d.geometry.TriangleMesh(cleaned)
        hole_input.triangle_normals = o3d.utility.Vector3dVector()
        filled = o3d.t.geometry.TriangleMesh.from_legacy(hole_input).fill_holes(
            hole_size=options.object_hole_radius).to_legacy()
        fv = np.asarray(filled.vertices)
        # Some sparse/non-manifold inputs make VTK emit invalid vertices.
        # A hole cap must stay inside the original geometry's bounding box.
        if (np.isfinite(fv).all() and (fv >= cleaned.get_min_bound() - 1e-5).all()
                and (fv <= cleaned.get_max_bound() + 1e-5).all()):
            cleaned = filled
        if not cleaned.has_vertex_colors():
            cleaned.paint_uniform_color([0.65] * 3)
    return (simplify_with_error(cleaned, options.visual_error),
            simplify_with_error(cleaned, options.collision_error))


def equal_grid(bounds, nx, ny):
    x0, y0, x1, y1 = bounds
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    return [dict(name=f"f1_struct_x{i}y{j}", ix=i, iy=j,
                 bounds=[float(xs[i]), float(ys[j]), float(xs[i + 1]), float(ys[j + 1])])
            for j in range(ny) for i in range(nx)]


def budget_grid(visual, collision, visual_cap, collision_cap, max_tile_size=15.0, max_tiles=1024, fixed_grid=None):
    """Refine the equal grid until EVERY final clipped mesh satisfies its cap."""
    if visual_cap < 2 or collision_cap < 2 or max_tile_size <= 0:
        raise ValueError("Triangle caps must be >=2 and tile size positive")
    lo = np.minimum(visual.get_min_bound(), collision.get_min_bound())[:2]
    hi = np.maximum(visual.get_max_bound(), collision.get_max_bound())[:2]
    extent = np.maximum(hi - lo, 1e-6)
    if not np.isfinite(extent).all() or (extent > 100000).any():
        raise ValueError(f"Invalid mesh extent: {extent}")
    nx, ny = [max(1, int(np.ceil(x / max_tile_size))) for x in extent]
    if fixed_grid is not None:
        if len(fixed_grid) != 2 or any(int(n) != n or n < 1 for n in fixed_grid):
            raise ValueError("Fixed grid must contain two positive integers")
        nx, ny = map(int, fixed_grid)
    while nx * ny <= max_tiles:
        tiles = equal_grid([*lo, *hi], nx, ny)
        outputs, worst = [], 0.0
        for tile in tiles:
            vm, cm = (m38.clip_mesh(mesh, tile["bounds"]) for mesh in (visual, collision))
            if not len(vm.triangles) and not len(cm.triangles):
                continue
            worst = max(worst, len(vm.triangles) / visual_cap, len(cm.triangles) / collision_cap)
            outputs.append((tile, vm, cm))
        if worst <= 1:
            return outputs, [int(nx), int(ny)]
        if fixed_grid is not None:
            raise ValueError(f"Fixed {nx}x{ny} grid exceeds triangle caps; increase caps or use automatic grid")
        # Increase by one along the longer cell axis; no fixed quadtree.
        if extent[0] / nx >= extent[1] / ny:
            nx += 1
        else:
            ny += 1
    raise ValueError(f"No equal grid fits budgets within {max_tiles} tiles; simplify geometry or increase caps")
