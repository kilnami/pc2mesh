"""Build a compact world for desk search from cleaned, segmented scan points.

Examples:
  python 52_optimize_world.py synth_clutter --target-size 1.2,0.7,0.75
  python 52_optimize_world.py office3f --out data/office3f/tiles_optimized

Existing segmentation is used when present (including refined model outputs).
Small objects remain in the background, not as separate model folders. Target
annotations and geometry-only desk candidates are recorded separately.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

import numpy as np
import open3d as o3d

from common import DATA_DIR
from compact_geometry import (GeometryOptions, build_structure, budget_grid, desk_candidate,
                              horizontal_box, infer_top_caps, object_policy, reconstruct_points)
from scan_texture import AtlasTooLarge, SourceColors, plan_atlas, write_model
from package_validation import validate_package

m38 = importlib.import_module("38_tiles")
m42 = importlib.import_module("42_objects")


def triple(text):
    values = np.fromstring(text, sep=",")
    if len(values) != 3 or not np.isfinite(values).all() or (values <= 0).any():
        raise argparse.ArgumentTypeError("Expected three positive sizes: x,y,z")
    return values.tolist()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quality(mesh, points, count=50000):
    if not len(mesh.triangles) or not len(points):
        return None
    points = points[np.linspace(0, len(points) - 1, min(count, len(points)), dtype=int)]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    distances = scene.compute_distance(o3d.core.Tensor(points, dtype=o3d.core.float32)).numpy()
    return {"sample_count": len(points), "within_3cm": float((distances <= 0.03).mean()),
            "within_5cm": float((distances <= 0.05).mean()), "p95_m": float(np.percentile(distances, 95))}


def build(args):
    started = time.monotonic()
    folder = DATA_DIR / args.name
    out = (args.out or folder / "tiles_optimized").resolve()
    if out.exists() and not args.overwrite:
        raise ValueError(f"Output exists: {out}; use a new --out or explicit --overwrite")
    if out == folder.resolve() or out in folder.resolve().parents:
        raise ValueError("Output cannot replace the dataset directory or its ancestors")
    pcd = o3d.io.read_point_cloud(str(folder / "normals.ply"))
    if not pcd.has_normals() or not len(pcd.points):
        raise ValueError("Run 31/32 first: normals.ply with normals is required")
    P, N = np.asarray(pcd.points), np.asarray(pcd.normals)
    if not pcd.has_colors():
        pcd.paint_uniform_color([0.65] * 3)
    C = np.asarray(pcd.colors)
    voxel = json.loads((folder / "inspect.json").read_text())["voxel"]
    labels_path = args.labels or folder / "objects.npz"
    if labels_path.exists():
        labels = np.load(labels_path)["labels"]
        if labels.shape != (len(P),):
            raise ValueError("Segmentation and point cloud have different lengths")
    else:
        labels, _, _ = m42.find_objects(P, N)
    options = GeometryOptions(plane_cell=args.plane_cell, visual_error=args.visual_error,
                              collision_error=args.collision_error, object_hole_radius=args.object_hole_radius,
                              threads=args.threads)
    exclusions = json.loads(args.openings.read_text()) if args.openings else []
    for box in exclusions:
        values = np.asarray(box, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all() or (values[:3] >= values[3:]).any():
            raise ValueError("Opening boxes must be finite [xmin,ymin,zmin,xmax,ymax,zmax] with positive sizes")
    annotations = json.loads(args.targets.read_text()) if args.targets else {}
    annotations = {int(k): v for k, v in annotations.items()}
    class_labels = {}
    for annotation in annotations.values():
        cls, label = annotation["class"], int(annotation["label"])
        if not isinstance(cls, str) or not cls or label < 1:
            raise ValueError("Confirmed target classes must have a name and a positive label")
        if (cls in class_labels and class_labels[cls] != label) or any(
                other != cls and old == label for other, old in class_labels.items()):
            raise ValueError("Target class names and label numbers must map one-to-one")
        class_labels[cls] = label
    unknown = set(annotations) - set(np.unique(labels[labels >= 0]).tolist())
    if unknown:
        raise ValueError(f"Target IDs missing from segmentation: {sorted(unknown)}")
    threshold = float(np.prod(args.target_size) * args.volume_factor)
    fixed_grid = getattr(args, "grid", None)
    report = dict(schema="compact_world_report/v1", dataset=args.name,
                  input_sha256=digest(folder / "normals.ply"),
                  labels_sha256=digest(labels_path) if labels_path.exists() else None,
                  targets_sha256=digest(args.targets) if args.targets else None,
                  openings_sha256=digest(args.openings) if args.openings else None,
                  parameters=dict(target_size=args.target_size, min_volume_m3=threshold,
                                  protect_desks=args.protect_desks, infer_object_tops=args.infer_object_tops,
                                  visual_cap=args.visual_cap, collision_cap=args.collision_cap,
                                  world_cap=args.world_cap, texture_max=args.texture_max,
                                  max_tile_size=args.max_tile_size, zip_max_mb=args.zip_max_mb,
                                  fixed_grid=fixed_grid,
                                  openings=exclusions, texel_size=args.texel_size, **asdict(options)),
                  objects=[], discarded_points=0)
    print(f"[입력] {len(P):,}점, 책상 기준 {args.target_size}, 개별 모델 최소 {threshold:.3f} m³", flush=True)

    visual, consumed, planes = build_structure(pcd, labels, options, exclusions)
    collision = o3d.geometry.TriangleMesh(visual)
    report["planes"] = planes
    print(f"[구조물] 평면 {len(planes)}장, 삼각형 {len(visual.triangles):,}, 처리한 점 {consumed.sum():,}", flush=True)
    objects = []
    for object_id in np.unique(labels[labels >= 0]):
        ids = np.flatnonzero(labels == object_id)
        decision = object_policy(P[ids], N[ids], threshold, args.protect_desks, int(object_id) in annotations)
        box, candidate = decision["observed_box"], decision["desk_candidate"]
        confirmed, separate = decision["confirmed_target"], decision["separate"]
        vm, cm = reconstruct_points(pcd.select_by_index(ids), voxel, options)
        if not len(vm.triangles):
            if confirmed or candidate or box["volume"] >= threshold:
                raise ValueError(f"Object {object_id} could not be reconstructed; refusing silent target loss")
            # Very sparse noise is counted explicitly, never called a saved object.
            report["discarded_points"] += len(ids)
            continue
        cap_report = []
        if args.infer_object_tops:
            caps, cap_report = infer_top_caps(pcd.select_by_index(ids), cm, exclusions)
            vm += caps
            cm += caps
        row = dict(id=int(object_id), points=len(ids), observed_box=box, separate=bool(separate),
                   desk_candidate=bool(candidate), confirmed_target=confirmed,
                   inferred_caps=cap_report,
                   visual_triangles=len(vm.triangles), collision_triangles=len(cm.triangles))
        if separate:
            origin = np.r_[P[ids, :2].mean(axis=0), 0.0]
            name = f"f1_obj_{int(object_id):03d}"
            row.update(name=name, pose=[*origin.tolist(), 0, 0, 0])
            objects.append((row, vm, cm))
        else:
            visual += vm
            collision += cm
        report["objects"].append(row)
        print(f"[물체 {object_id}] {box['volume']:.3f} m³ → {'개별 모델' if separate else '배경에 합침'}, "
              f"보기 {len(vm.triangles):,} / 충돌 {len(cm.triangles):,}" + (" (책상 후보 보호)" if candidate else ""), flush=True)

    # Unfitted structure and small components remain visible/collidable.
    remaining = np.flatnonzero((labels < 0) & ~consumed)
    if len(remaining):
        residual = pcd.select_by_index(remaining)
        groups = np.asarray(residual.cluster_dbscan(eps=0.12, min_points=4))
        for group in np.unique(groups[groups >= 0]):
            ids = remaining[groups == group]
            vm, cm = reconstruct_points(pcd.select_by_index(ids), voxel, options)
            if len(vm.triangles):
                visual += vm
                collision += cm
            else:
                report["discarded_points"] += len(ids)
        report["discarded_points"] += int((groups < 0).sum())
    if not len(visual.triangles) or not len(collision.triangles):
        raise ValueError("Empty background after reconstruction")

    # Refine equal spatial cells for geometry AND metric texture density.
    extent = np.maximum(visual.get_max_bound(), collision.get_max_bound())[:2] - np.minimum(
        visual.get_min_bound(), collision.get_min_bound())[:2]
    # Start with the whole floor. Triangle/texture budgets trigger division;
    # a metric tile-size limit is optional, not an implicit fixed grid.
    tile_size = args.max_tile_size or float(extent.max()) * (1 + 1e-9)
    for _ in range(16):
        tiles, grid = budget_grid(visual, collision, args.visual_cap, args.collision_cap, tile_size,
                                  fixed_grid=fixed_grid)
        try:
            plans = [plan_atlas(vm, args.texel_size, args.texture_max) for _, vm, _ in tiles]
            break
        except AtlasTooLarge:
            if fixed_grid is not None:
                raise ValueError("Fixed grid exceeds texture budget; increase --texel-size or --texture-max")
            tile_size *= 0.75
    else:
        raise ValueError("Cannot fit texture budgets after 16 equal-grid refinements")
    object_plans = []
    for row, vm, cm in objects:
        if len(vm.triangles) > args.visual_cap or len(cm.triangles) > args.collision_cap:
            raise ValueError(f"Object {row['id']} exceeds model triangle budget; inspect segmentation")
        object_plans.append(plan_atlas(vm, args.texel_size, args.texture_max))
    world_total = sum(len(vm.triangles) for _, vm, _ in tiles + objects)
    if world_total > args.world_cap:
        raise ValueError(f"World has {world_total:,} visual triangles, cap {args.world_cap:,}")
    print(f"[격자] {grid[0]}×{grid[1]}, 타일 {len(tiles)}, 개별 물체 {len(objects)}, 전체 보기 {world_total:,}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=out.name + ".building-", dir=out.parent))
    zip_path = staging.parent / (staging.name + ".zip")
    source = SourceColors(P, C, args.threads)
    try:
        includes, tile_rows, object_rows = [], [], []
        for (tile, vm, cm), plan in zip(tiles, plans):
            name = tile["name"]
            print(f"[텍스처] {name}: {plan.size}²", flush=True)
            size = write_model(staging / "models" / name, name, vm, cm, source,
                               args.texel_size, args.texture_max, plan)
            tile_rows.append(dict(model=name, level="1F", bounds=tile["bounds"],
                                  visual_triangles=len(vm.triangles), collision_triangles=len(cm.triangles), texture_px=size))
            includes.append(f'<include><uri>model://{name}</uri><name>{name}</name></include>')
        for (row, vm, cm), plan in zip(objects, object_plans):
            name, origin = row["name"], np.array(row["pose"][:3])
            # Bake in world space, then translate OBJ geometry to model coordinates.
            write_model(staging / "models" / name, name, vm, cm, source,
                        args.texel_size, args.texture_max, plan)
            for kind in ("visual", "collision"):
                path = staging / "models" / name / f"{kind}.obj"
                lines = []
                for line in path.read_text().splitlines(keepends=True):
                    if line.startswith("v "):
                        v = np.fromstring(line[2:], sep=" ")[:3] - origin
                        line = "v " + " ".join(f"{x:.9g}" for x in v) + "\n"
                    lines.append(line)
                path.write_text("".join(lines))
            object_rows.append({**row, "texture_px": plan.size})
            pose = " ".join(str(x) for x in row["pose"])
            includes.append(f'<include><uri>model://{name}</uri><name>{name}</name><pose>{pose}</pose></include>')
        (staging / "world.sdf").write_text(m38.WORLD_SDF.format(
            world=args.name.replace("/", "_") + "_optimized", plugins=m38.PLUGINS, includes="\n".join(includes)))
        # The importer forbids extra fields in world_tiles/v1. Costs remain in report.json.
        tile_manifest = [{key: row[key] for key in ("model", "level", "bounds")} for row in tile_rows]
        (staging / "tiles.json").write_text(json.dumps(dict(schema="world_tiles/v1", tiles=tile_manifest), indent=2))
        (staging / "objects.json").write_text(json.dumps(dict(objects=object_rows), indent=2))
        # Never turn a geometric candidate into a ground-truth class automatically.
        targets = dict(schema="world_targets/v1", gt_labels={}, target_models={}, target_classes={})
        for row in object_rows:
            if row["confirmed_target"]:
                annotation = annotations[row["id"]]
                cls, label = annotation["class"], int(annotation["label"])
                targets["gt_labels"][cls] = label
                targets["target_models"][str(row["id"])]=row["name"]
                targets["target_classes"][str(row["id"])]=cls
        (staging / "targets.json").write_text(json.dumps(targets, indent=2))
        (staging / "target_candidates.json").write_text(json.dumps(
            dict(class_hint="table", confirmed=False, objects=[r for r in object_rows if r["desk_candidate"]]), indent=2))
        full = o3d.geometry.TriangleMesh(visual)
        for _, vm, _ in objects:
            full += vm
        report.update(grid=grid, tiles=tile_rows, model_count=len(tile_rows) + len(object_rows),
                      visual_triangles=world_total,
                      collision_triangles=sum(len(cm.triangles) for _, _, cm in tiles + objects),
                      source_coverage=quality(full, P),
                      structure_coverage=quality(visual, P[consumed]),
                      seconds_before_zip=time.monotonic() - started)
        report["file_validation"] = validate_package(staging, args.visual_cap, args.collision_cap,
                                                       args.world_cap, args.texture_max)
        (staging / "report.json").write_text(json.dumps(report, indent=2))
        (staging / "README.txt").write_text(
            "Compact scan world. Units: meters, Z up. Single-floor input.\n"
            "Run: IGN_GAZEBO_RESOURCE_PATH=$PWD/models ign gazebo world.sdf\n"
            "Small objects remain in background tiles. Geometric desk candidates are NOT ground truth.\n"
            "Inspect target_candidates.json; confirmed annotations alone enter targets.json.\n"
            "Inferred hole filling can be overridden with --openings (world-space 3D exclusion boxes).\n"
            "See report.json for inputs, parameters, budgets and source-surface coverage.\n")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(staging.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(staging))
        report["zip_bytes"] = zip_path.stat().st_size
        report["seconds"] = time.monotonic() - started
        if report["zip_bytes"] > args.zip_max_mb * 1024**2:
            zip_path.unlink()
            raise ValueError("ZIP exceeds configured package cap")
        if out.exists():
            shutil.rmtree(out)
        staging.rename(out)
        zip_path.replace(out.parent / (out.name + ".zip"))
        # Archive and directory retain identical report.json bytes. Archive size
        # and end-to-end duration live outside the package to avoid self-reference.
        (out.parent / (out.name + ".metrics.json")).write_text(json.dumps(report, indent=2))
        print(f"[완료] {out}, ZIP {report['zip_bytes']/1024**2:.1f} MiB, {report['seconds']:.1f}초", flush=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        raise
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--out", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--target-size", type=triple, default=[1.2, 0.7, 0.75])
    p.add_argument("--volume-factor", type=float, default=1.0)
    p.add_argument("--targets", type=Path, help='JSON mapping object ID to {"class":"table","label":1}')
    p.add_argument("--openings", type=Path, help="JSON list of real opening boxes [xmin,ymin,zmin,xmax,ymax,zmax]")
    p.add_argument("--protect-desks", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--infer-object-tops", action=argparse.BooleanOptionalAction, default=True,
                   help="윗면이 안 찍힌 물체의 수평 덮개를 가장자리 높이로 추정")
    p.add_argument("--plane-cell", type=float, default=0.05)
    p.add_argument("--visual-error", type=float, default=0.008)
    p.add_argument("--collision-error", type=float, default=0.015)
    p.add_argument("--object-hole-radius", type=float, default=0.15,
                   help="물체의 스캔 누락 경계에 덮개를 붙일 최대 반경 [m]")
    p.add_argument("--visual-cap", type=int, default=1_000_000)
    p.add_argument("--collision-cap", type=int, default=100_000)
    p.add_argument("--world-cap", type=int, default=30_000_000)
    p.add_argument("--max-tile-size", type=float,
                   help="선택적인 타일 한 변 상한 [m]; 기본은 삼각형/텍스처 예산으로만 분할")
    p.add_argument("--grid", type=int, nargs=2, metavar=("NX", "NY"),
                   help="고정 등분 격자. 예: --grid 3 3. 예산 초과 시 추가 분할 대신 오류")
    p.add_argument("--texture-max", type=int, default=8192)
    p.add_argument("--texel-size", type=float, default=0.01)
    p.add_argument("--zip-max-mb", type=float, default=1024)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.grid is not None and (min(args.grid) < 1 or args.max_tile_size is not None):
        p.error("--grid requires positive counts and cannot be combined with --max-tile-size")
    positive = [args.volume_factor, args.plane_cell, args.visual_error, args.collision_error,
                args.zip_max_mb, args.threads, args.visual_cap, args.collision_cap,
                args.world_cap, args.texture_max, args.texel_size]
    if args.max_tile_size is not None:
        positive.append(args.max_tile_size)
    if not np.isfinite(positive).all() or min(positive) <= 0:
        p.error("Size, error, budget and thread settings must be positive")
    if not np.isfinite(args.object_hole_radius) or args.object_hole_radius < 0:
        p.error("Object hole radius must be finite and nonnegative")
    o3d.utility.random.seed(0)
    build(args)


if __name__ == "__main__":
    main()
