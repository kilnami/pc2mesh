"""Measure compact worlds against a baseline and synthetic ground truth.

Uses the actual packaged OBJ/SDF files. All numbers are CPU/synthetic evidence;
they are not claims about robot hardware or Gazebo GPU rendering performance.
"""
import argparse
import importlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import open3d as o3d
import pybullet as pb
from scipy.spatial import cKDTree

from common import DATA_DIR
from world_mesh import load_world_mesh


def scene(mesh):
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return s


def distances(s, points):
    return s.compute_distance(o3d.core.Tensor(points, dtype=o3d.core.float32)).numpy()


def height(s, xy, z):
    rays = np.c_[xy, np.full(len(xy), z), np.zeros((len(xy), 2)), -np.ones(len(xy))]
    t = s.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.float32))["t_hit"].numpy()
    return z - t


def physics(mesh, xy, seconds=3, radius=0.035):
    """Same XY probes for both worlds; no hidden floor is added."""
    start = time.monotonic()
    sid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, -9.81)
        pb.setTimeStep(1 / 240)
        # The Python array API limits indices per call. Split the triangle list
        # without changing any surface or adding a support floor.
        vertices, triangles = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        parts = 0
        for offset in range(0, len(triangles), 50_000):
            ids, local = np.unique(triangles[offset:offset + 50_000], return_inverse=True)
            shape = pb.createCollisionShape(pb.GEOM_MESH, vertices=vertices[ids].tolist(),
                                            indices=local.ravel().tolist(), flags=pb.GEOM_FORCE_CONCAVE_TRIMESH)
            pb.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape)
            parts += 1
        floor_z = height(scene(mesh), xy, 0.2)
        sphere = pb.createCollisionShape(pb.GEOM_SPHERE, radius=radius)
        # Probes are above the intended floor, including places where it is missing.
        balls = [pb.createMultiBody(baseMass=0.05, baseCollisionShapeIndex=sphere,
                                    basePosition=[x, y, 0.13]) for x, y in xy]
        for _ in range(int(seconds * 240)):
            pb.stepSimulation()
        positions = np.array([pb.getBasePositionAndOrientation(b)[0] for b in balls])
        return dict(probes=len(balls), collision_parts=parts, missing_support=int((~np.isfinite(floor_z)).sum()),
                    fell_below_floor=int((positions[:, 2] < -0.1).sum()),
                    seconds=time.monotonic() - start)
    finally:
        pb.disconnect(sid)


def check(args):
    folder = DATA_DIR / args.name
    pcd = o3d.io.read_point_cloud(str(folder / "normals.ply"))
    P = np.asarray(pcd.points)
    rng = np.random.default_rng(0)
    sample_ids = rng.choice(len(P), min(len(P), 100000), replace=False)
    source = P[sample_ids]
    source_tree = cKDTree(P)
    # Use observed floor XY, shared between both packages.
    floor_points = P[(P[:, 2] > -0.03) & (P[:, 2] < 0.03)]
    xy = floor_points[rng.choice(len(floor_points), min(len(floor_points), 200), replace=False), :2]
    gt_scene = gt_points = gt_ids = gt_names = gt_objects = None
    if args.name == "synth_clutter":
        m21, m42 = importlib.import_module("21_make_synth_room"), importlib.import_module("42_objects")
        transform = np.loadtxt(folder / "prepared_transform.txt")
        gt = m21.build_clutter_room().transform(transform)
        gt_scene = scene(gt)
        o3d.utility.random.seed(0)
        gt_points = np.asarray(gt.sample_points_uniformly(150000).points)
        # Evaluate completion on observed GT, separately from deliberate hidden surfaces.
        observed = source_tree.query(gt_points, workers=4)[0] <= 0.03
        gt_points = gt_points[observed]
        gt_ids, gt_names = m42.gt_labels(source, args.name)
        _, gt_objects = m42.gt_object_meshes(args.name)
        # Add floor under both tables, including unobserved floor cells.
        grid = np.array([[x, y, 0] for x in np.arange(0.2, 7.8, 0.5) for y in np.arange(0.2, 5.8, 0.5)])
        xy = (np.c_[grid, np.ones(len(grid))] @ transform.T)[:, :2]
    results = {}
    for label, pkg in [("baseline", args.baseline), ("optimized", args.package)]:
        if pkg is None:
            continue
        start = time.monotonic()
        visual, collision = load_world_mesh(pkg, "visual"), load_world_mesh(pkg, "collision")
        load_seconds = time.monotonic() - start
        s = scene(visual)
        d = distances(s, source)
        o3d.utility.random.seed(0)
        generated = np.asarray(visual.sample_points_uniformly(100000).points)
        row = dict(visual_triangles=len(visual.triangles), collision_triangles=len(collision.triangles),
                   package_bytes=sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()),
                   cpu_mesh_load_seconds=load_seconds,
                   observed_coverage_3cm=float((d <= 0.03).mean()),
                   observed_coverage_5cm=float((d <= 0.05).mean()),
                   observed_p95_m=float(np.percentile(d, 95)),
                   unsupported_surface_5cm=float((source_tree.query(generated, workers=4)[0] > 0.05).mean()))
        if gt_scene is not None:
            row["gt_accuracy_3cm"] = float((distances(gt_scene, generated) <= 0.03).mean())
            row["gt_observed_completeness_3cm"] = float((distances(s, gt_points) <= 0.03).mean())
            row["objects"] = {name: dict(points=int((gt_ids == k).sum()), coverage_3cm=float((d[gt_ids == k] <= 0.03).mean()))
                              for k, name in enumerate(gt_names) if (gt_ids == k).any()}
            row["object_top_support"] = {}
            collision_scene = scene(collision)
            for name, obj in zip(gt_names, gt_objects):
                lo, hi = obj.get_min_bound(), obj.get_max_bound()
                xx, yy = np.meshgrid(np.linspace(lo[0] + 0.03, hi[0] - 0.03, 15),
                                     np.linspace(lo[1] + 0.03, hi[1] - 0.03, 15))
                probes = np.c_[xx.ravel(), yy.ravel()]
                z0 = hi[2] + 0.1
                expected = height(scene(obj), probes, z0)
                actual = height(collision_scene, probes, z0)
                valid = np.isfinite(expected)
                row["object_top_support"][name] = dict(probes=int(valid.sum()),
                    match_5cm=float((np.abs(actual[valid] - expected[valid]) <= 0.05).mean()))
        if not args.no_physics:
            row["cpu_physics"] = physics(collision, xy)
        if label == "optimized":
            report = json.loads((pkg / "report.json").read_text())
            row["saved_objects"] = sum(o["separate"] for o in report["objects"])
            row["background_objects"] = sum(not o["separate"] for o in report["objects"])
            archive = pkg.parent / (pkg.name + ".zip")
            if archive.exists():
                with zipfile.ZipFile(archive) as z:
                    row["archive_matches_directory"] = all(z.read(f.relative_to(pkg).as_posix()) == f.read_bytes()
                                                            for f in pkg.rglob("*") if f.is_file())
                row["zip_bytes"] = archive.stat().st_size
        results[label] = row
        print(label, json.dumps(row, ensure_ascii=False), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-physics", action="store_true")
    check(p.parse_args())


if __name__ == "__main__":
    main()
