"""Behavioral gates for simplified structure, target retention and equal tiles."""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compact_geometry import (GeometryOptions, build_structure, budget_grid, complete_mask, desk_candidate,
                              horizontal_box, infer_top_caps, mask_rectangles, mesh_from_arrays, planar_surface,
                              simplify_with_error)
from scan_texture import SourceColors, bake, plan_atlas, write_obj_precise


def test_volume_is_rotation_independent_and_flat_scan_is_supported():
    box = o3d.geometry.TriangleMesh.create_box(1.2, 0.7, 0.75)
    box.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, 0.71]))
    assert horizontal_box(np.asarray(box.vertices))["volume"] == pytest.approx(0.63)
    assert horizontal_box(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]))["volume"] == 0


def test_scan_hole_filled_but_doorway_is_open():
    wall = np.ones((60, 30), bool)
    wall[20:30, :21] = False  # 1 m wide, 2.1 m tall door
    wall[40:43, 8:11] = False  # enclosed scan hole
    out = complete_mask(wall, "wall", 0.1)
    assert not out[25, :20].any()
    assert out[41, 9]
    floor = np.ones((30, 30), bool)
    floor[10:20, 10:20] = False
    assert complete_mask(floor, "floor", 0.1).all()


def test_flat_rectangle_uses_two_triangles_and_honors_explicit_opening():
    x, y = np.meshgrid(np.arange(0.05, 4, 0.1), np.arange(0.05, 3, 0.1))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    mesh, _ = planar_surface(points, np.array([0., 0., 1.]), 0, "floor", GeometryOptions(plane_cell=0.1))
    assert len(mesh.triangles) == 2
    assert mesh.get_surface_area() == pytest.approx(12)
    opened, _ = planar_surface(points, np.array([0., 0., 1.]), 0, "floor", GeometryOptions(plane_cell=0.1),
                                [[1, 1, -0.1, 2, 2, 0.1]])
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(opened))
    hits = scene.cast_rays(o3d.core.Tensor([[1.5, 1.5, 1, 0, 0, -1], [0.5, 0.5, 1, 0, 0, -1]], dtype=o3d.core.float32))["t_hit"].numpy()
    assert np.isinf(hits[0]) and np.isfinite(hits[1])


def test_rectangle_merging_preserves_irregular_footprint():
    rng = np.random.default_rng(1)
    mask = rng.random((20, 30)) > 0.4
    rebuilt = np.zeros_like(mask)
    for a, b, c, d in mask_rectangles(mask):
        assert not rebuilt[a:c, b:d].any()
        rebuilt[a:c, b:d] = True
    np.testing.assert_array_equal(rebuilt, mask)


def test_floor_under_wall_adjacent_desk_is_completed():
    x, y = np.meshgrid(np.arange(0.025, 4, 0.05), np.arange(0.025, 3, 0.05))
    full = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    # Occlusion touches the outside; binary_fill_holes alone cannot recover it.
    hidden = (full[:, 0] > 2) & (full[:, 1] < 1)
    observed = full[~hidden]
    footprint = full.copy()
    footprint[hidden, 2] = 0.75
    mesh, _ = planar_surface(observed, np.array([0., 0., 1.]), 0, "floor", GeometryOptions(),
                              footprint_points=footprint)
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rays = o3d.core.Tensor([[3.5, 0.3, 0.2, 0, 0, -1]], dtype=o3d.core.float32)
    assert s.cast_rays(rays)["t_hit"].numpy()[0] == pytest.approx(0.2)


def test_dense_region_forces_refinement_with_equal_sizes():
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.3, resolution=10).translate([0.4, 0.4, 0.4])
    floor = mesh_from_arrays([[0, 0, 0], [3, 0, 0], [3, 2, 0], [0, 2, 0]], [[0, 1, 2], [0, 2, 3]])
    mesh.paint_uniform_color([0.5] * 3)
    mesh += floor
    tiles, grid = budget_grid(mesh, mesh, 180, 180, max_tile_size=15)
    assert grid[0] * grid[1] > 1
    sizes = []
    for tile, visual, collision in tiles:
        assert len(visual.triangles) <= 180 and len(collision.triangles) <= 180
        bounds = tile["bounds"]
        sizes.append(np.array(bounds[2:]) - bounds[:2])
    np.testing.assert_allclose(sizes, np.broadcast_to(sizes[0], np.shape(sizes)))


def test_tabletop_only_scan_is_protected_but_chair_seat_is_not():
    x, y = np.meshgrid(np.arange(0, 1.2, 0.03), np.arange(0, 0.7, 0.03))
    points = np.c_[x.ravel(), y.ravel(), np.full(x.size, 0.75)]
    normals = np.tile([0, 0, 1], (len(points), 1))
    assert horizontal_box(points)["volume"] == 0
    assert desk_candidate(points, normals)
    points[:, 2] = 0.45
    assert not desk_candidate(points, normals)


def test_texture_retains_scan_detail_on_two_triangle_plane():
    mesh = mesh_from_arrays([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    x, y = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    red = points[:, 0] < 0.5
    colors = np.c_[red, np.zeros(len(points)), ~red].astype(float)
    charts = plan_atlas(mesh, 0.02, 256)
    image, uv = bake(mesh, SourceColors(points, colors, workers=1), charts, 0.02)
    assert (image[:, :, 0] == 255).sum() > 300
    assert (image[:, :, 2] == 255).sum() > 300
    assert ((uv >= 0) & (uv <= 1)).all()


def test_simplification_never_creates_faraway_vertices():
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1, resolution=12)
    simple = simplify_with_error(mesh, 0.02, samples=2000)
    assert (simple.get_min_bound() >= mesh.get_min_bound() - 0.02).all()
    assert (simple.get_max_bound() <= mesh.get_max_bound() + 0.02).all()


def test_inferred_top_closes_rim_without_filling_space_below_or_explicit_opening():
    edge = np.linspace(0, 1, 61)
    perimeter = np.vstack([np.c_[1.2 * edge, np.zeros_like(edge)],
                           np.c_[1.2 * edge, np.full_like(edge, 0.7)],
                           np.c_[np.zeros_like(edge), 0.7 * edge],
                           np.c_[np.full_like(edge, 1.2), 0.7 * edge]])
    points = np.vstack([np.c_[perimeter, np.full(len(perimeter), z)] for z in np.linspace(0.1, 0.75, 15)])
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.normals = o3d.utility.Vector3dVector(np.tile([1., 0, 0], (len(points), 1)))
    # Four observed vertical sides with no top; their lower points must not
    # cause spurious internal shelves at each height.
    vertices = [[x, y, z] for z in (0.1, 0.75) for x, y in ((0, 0), (1.2, 0), (1.2, 0.7), (0, 0.7))]
    sides = []
    for i in range(4):
        j = (i + 1) % 4
        sides.extend([[i, j, i + 4], [j, j + 4, i + 4]])
    mesh = mesh_from_arrays(vertices, sides)
    cap, info = infer_top_caps(pcd, mesh)
    assert len(info) == 1 and info[0]["inferred"]
    np.testing.assert_allclose(np.asarray(cap.vertices)[:, 2], 0.75)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(cap))
    rays = [[0.6, 0.35, 1, 0, 0, -1], [0.6, -0.2, 0.3, 0, 1, 0]]
    hits = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.float32))["t_hit"].numpy()
    assert hits[0] == pytest.approx(0.25) and np.isinf(hits[1])
    excluded, info = infer_top_caps(pcd, mesh, [[0.4, 0.2, 0.7, 0.8, 0.5, 0.8]])
    assert not len(excluded.triangles) and not info


def test_obj_export_preserves_shared_boundary_at_building_scale(tmp_path):
    boundary = 14.5198730123
    mesh = mesh_from_arrays([[boundary, -12.572941, 0], [boundary, 8.329413, 0],
                             [boundary - 2, 8.329413, 0]], [[0, 1, 2]])
    path = tmp_path / "tile.obj"
    write_obj_precise(path, mesh)
    written = np.array([[float(v) for v in line.split()[1:4]] for line in path.read_text().splitlines()
                        if line.startswith("v ")])
    np.testing.assert_allclose(written, np.asarray(mesh.vertices), atol=1e-10, rtol=0)
    # The OBJ reader converts through float32; that should still stay well
    # inside the final package validator's 10 micrometer boundary tolerance.
    read_back = o3d.io.read_triangle_mesh(str(path))
    np.testing.assert_allclose(np.asarray(read_back.vertices), np.asarray(mesh.vertices), atol=1e-6, rtol=0)


def test_noisy_floor_band_does_not_create_a_second_room_wide_floor():
    x, y = np.meshgrid(np.arange(0.025, 4, 0.05), np.arange(0.025, 3, 0.05))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    # A dense local patch at +5 cm used to produce another room-sized plane.
    u, v = np.meshgrid(np.linspace(1, 1.5, 30), np.linspace(1, 1.5, 30))
    points = np.vstack([points, np.c_[u.ravel(), v.ravel(), np.full(u.size, 0.05)]])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.normals = o3d.utility.Vector3dVector(np.tile([0., 0, 1], (len(points), 1)))
    o3d.utility.random.seed(0)
    mesh, consumed, planes = build_structure(cloud, np.full(len(points), -1), GeometryOptions())
    assert len(planes) == 1 and consumed.all()
    assert mesh.get_surface_area() == pytest.approx(12, abs=0.1)
    assert mesh.get_max_bound()[2] < 0.01


def test_fixed_nine_cells_preserve_extent_and_reject_budget_overflow():
    mesh = o3d.geometry.TriangleMesh.create_box(6, 3, 1)
    mesh.paint_uniform_color([0.6, 0.6, 0.6])
    tiles, grid = budget_grid(mesh, mesh, 1000, 1000, fixed_grid=[3, 3])
    assert grid == [3, 3]
    assert len(tiles) == 9
    for row, visual, collision in tiles:
        bounds = np.array(row['bounds'])
        np.testing.assert_allclose(bounds[2:] - bounds[:2], [2, 1])
        assert len(visual.triangles) and len(collision.triangles)
    with pytest.raises(ValueError, match='exceeds triangle caps'):
        budget_grid(mesh, mesh, 2, 2, fixed_grid=[3, 3])
