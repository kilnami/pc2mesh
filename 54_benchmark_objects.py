"""Re-run object separation and measure the compact export policy against GT.

No input labels or existing packages are overwritten. The fresh path runs
42.find_objects, exactly the fallback used by 52. The selection stage calls
the same object_policy as 52; it does not split or merge input instances.
This measures point instances and model eligibility, not meshing success.
"""
import argparse
import csv
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import re
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from common import DATA_DIR
from compact_geometry import object_policy

m42 = importlib.import_module("42_objects")
m47 = importlib.import_module("47_score_seg")
m52 = importlib.import_module("52_optimize_world")
DEFAULT_ROOMS = ["synth_clutter", "s3dis_conferenceRoom_1", "s3dis_office_1",
                 "s3dis_office_31", "s3dis_hallway_6", "s3dis_pantry_1"]


def select_models(P, N, labels, threshold):
    result, decisions = labels.copy(), []
    for identifier in np.unique(labels[labels >= 0]):
        ids = np.flatnonzero(labels == identifier)
        decision = object_policy(P[ids], N[ids], threshold, protect_desks=True, confirmed=False)
        decisions.append(dict(id=int(identifier), points=len(ids), **decision))
        if not decision["separate"]:
            result[ids] = m42.SMALL
    return result, decisions


def measure(labels, gt):
    valid = ~gt["void"]
    pred = np.where(labels >= 0, labels, -1)
    # Apply the same majority-void exclusion before matching and counting so
    # PQ and precision/recall use exactly the same eligible predictions.
    judged = m47.judged_predictions(pred, valid)
    scoring = labels.copy()
    scoring[(labels >= 0) & ~np.isin(labels, judged)] = m42.SMALL
    result = m47.evaluate(scoring, gt)
    matched = {g: (p, iou) for p, g, iou in m47.match(scoring, gt["inst"], valid, 0.5)}
    pred_counts = {int(p): int(((scoring == p) & valid).sum()) for p in judged}
    rows = []
    for g in np.unique(gt["inst"][valid & (gt["inst"] >= 0)]):
        mine = valid & (gt["inst"] == g)
        ids, counts = np.unique(scoring[mine & (scoring >= 0)], return_counts=True)
        best, best_iou, fragments = None, 0.0, 0
        if len(ids):
            ious = np.array([n / (mine.sum() + pred_counts[int(p)] - n) for p, n in zip(ids, counts)])
            k = int(np.argmax(ious))
            best, best_iou = int(ids[k]), float(ious[k])
            fragments = int((counts >= 0.1 * mine.sum()).sum())
        name = str(gt["names"][g])
        rows.append(dict(gt_id=int(g), name=name, class_name=re.sub(r"_?\d+$", "", name),
                         points=int(mine.sum()), matched=g in matched, best_prediction=best,
                         best_iou=best_iou, fragments_10pct=fragments,
                         points_in_individual_models=float((labels[mine] >= 0).mean())))
    tables = [row for row in rows if row["class_name"] == "table"]
    table_ids = [row["gt_id"] for row in tables]
    table_points = np.isin(gt["inst"], table_ids) & valid
    objects = (gt["inst"] >= 0) & valid
    result.update(total_clusters=int(len(np.unique(labels[labels >= 0]))),
                  table_gt=len(tables), table_tp=sum(row["matched"] for row in tables),
                  table_point_retention=float((labels[table_points] >= 0).mean()) if table_points.any() else None,
                  table_points=int(table_points.sum()),
                  table_points_kept=int(((labels >= 0) & table_points).sum()),
                  object_points=int(objects.sum()), object_points_kept=int(((labels >= 0) & objects).sum()),
                  instances=rows)
    return result


def draw_room(P, gt, methods, path, name):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    arrays = [gt["inst"], methods["fresh_raw"], methods["fresh_selected"]]
    titles = ["GT instances", "Fresh automatic separation", "After compact model selection"]
    sample = np.linspace(0, len(P) - 1, min(len(P), 60000), dtype=int)
    for ax, labels, title in zip(axes, arrays, titles):
        ax.scatter(P[sample, 0], P[sample, 1], c="#dddddd", s=0.15, rasterized=True)
        for identifier in np.unique(labels[labels >= 0]):
            ids = np.flatnonzero(labels == identifier)
            shown = ids[::max(1, len(ids) // 4000)]
            color = np.random.default_rng(int(identifier) + 21).uniform(0.1, 0.8, 3)
            ax.scatter(P[shown, 0], P[shown, 1], s=0.6, color=color, rasterized=True)
            center = np.median(P[ids, :2], axis=0)
            ax.text(*center, str(identifier), fontsize=6, ha="center", color="black")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    fig.suptitle(f"{name} — colors/IDs identify instances within each panel", fontsize=13)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def aggregate(rooms, method):
    rows = [room["methods"][method] for room in rooms.values() if method in room["methods"]]
    detail = [r["ap_detail"]["0.5"] for r in rows]
    tp, fp, fn = (sum(r[k] for r in detail) for k in ("tp", "fp", "fn"))
    return dict(rooms=len(rows), tp=tp, fp=fp, fn=fn,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                macro_object_pq=float(np.mean([r["pq_things"] for r in rows])),
                table_tp=sum(r["table_tp"] for r in rows), table_gt=sum(r["table_gt"] for r in rows),
                table_point_retention=sum(r["table_points_kept"] for r in rows) / max(sum(r["table_points"] for r in rows), 1))


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    source_dir = args.out / "source"
    source_dir.mkdir()
    files = ["21_make_synth_room.py", "34_export.py", "42_objects.py", "47_score_seg.py",
             "52_optimize_world.py", "compact_geometry.py", "54_benchmark_objects.py"]
    hashes = {}
    for filename in files:
        source = Path(__file__).parent / filename
        hashes[filename] = m52.digest(source)
        shutil.copyfile(source, source_dir / filename)
    report = dict(schema="object_separation_benchmark/v1", created_at=datetime.now(timezone.utc).isoformat(),
        code_sha256=hashes, parameters=dict(seed=0, gap=m42.OBJ_GAP, min_volume_m3=args.min_volume,
                                          protect_desks=True, min_gt_points=m42.MIN_UNIT_POINTS, match_iou_strict=0.5),
        scope="Point-instance separation and individual-model eligibility; no mesh reconstruction or target GT used for selection.",
        limitations=["Previously inspected rooms, not a held-out generalization benchmark.",
                     "S3DIS evaluates table/chair/sofa/bookcase; other object classes and small GT instances are void.",
                     "Cached Mask3D is a reference re-score, not fresh inference or official benchmark AP.",
                     "A background object is absent as an individual model but still remains in the exported world."], rooms={})
    for name in args.names:
        start = time.monotonic()
        folder = DATA_DIR / name
        print(f"[start] {name}", flush=True)
        cloud = o3d.io.read_point_cloud(str(folder / "normals.ply"))
        P, N = np.asarray(cloud.points), np.asarray(cloud.normals)
        o3d.utility.random.seed(0)
        t = time.monotonic()
        fresh, _, _ = m42.find_objects(P, N)
        inference_seconds = time.monotonic() - t
        methods = {"fresh_raw": fresh}
        provenance = dict(normals_sha256=m52.digest(folder / "normals.ply"),
                          transform_sha256=m52.digest(folder / "prepared_transform.txt"))
        cached = folder / "objects.npz"
        if cached.exists():
            labels = np.load(cached)["labels"]
            if labels.shape != fresh.shape:
                raise ValueError(f"Cached labels shape mismatch: {name}")
            methods["existing_raw"] = labels
            provenance["existing_labels_sha256"] = m52.digest(cached)
        reference = DATA_DIR / "mask3d/voxel_002_final" / f"{name}_labels.npz"
        if reference.exists():
            meta = json.loads(reference.with_name(f"{name}_inference.json").read_text())
            if meta["input_sha256"] != provenance["normals_sha256"]:
                raise ValueError(f"Mask3D cached input hash mismatch: {name}")
            methods["mask3d_raw"] = np.load(reference)["mask3d_partition_dbscan"]
            provenance["mask3d_labels_sha256"] = m52.digest(reference)
        decisions = {}
        for method, labels in list(methods.items()):
            selected, decision = select_models(P, N, labels, args.min_volume)
            methods[method.replace("_raw", "_selected")] = selected
            decisions[method] = decision
        # Ground truth is read only after all prediction/selection has finished.
        gt = m47.synth_gt(P, name) if name == "synth_clutter" else m47.s3dis_gt(P, name, "instance")
        if name.startswith("s3dis"):
            provenance["gt_sha256"] = m52.digest(folder / "raw/gt_points.npz")
        scored = {method: measure(labels, gt) for method, labels in methods.items()}
        room = dict(points=len(P), fresh_inference_seconds=inference_seconds, provenance=provenance,
                    fresh_equals_existing=bool(np.array_equal(fresh, methods.get("existing_raw"))),
                    decisions=decisions, methods=scored, elapsed_seconds=time.monotonic() - start)
        report["rooms"][name] = room
        np.savez_compressed(args.out / f"{name}_labels.npz", **methods)
        (args.out / f"{name}.json").write_text(json.dumps(room, indent=2, ensure_ascii=False))
        draw_room(P, gt, methods, args.out / f"{name}.png", name)
        for method, result in scored.items():
            d = result["ap_detail"]["0.5"]
            print(f"  {method}: TP {d['tp']}/{result['n_gt']} FP {d['fp']}, "
                  f"P {d['precision']:.3f} R {d['recall']:.3f}, tables {result['table_tp']}/{result['table_gt']}", flush=True)
        (args.out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    methods = sorted(set().union(*(r["methods"] for r in report["rooms"].values())))
    report["s3dis_totals"] = {method: aggregate({k: v for k, v in report["rooms"].items() if k.startswith("s3dis")}, method)
                               for method in methods}
    (args.out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (args.out / "summary.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "method", "GT", "TP50", "FP50", "FN50", "precision50", "recall50", "table_TP50", "table_GT", "table_point_retention"])
        for name, room in report["rooms"].items():
            for method, result in room["methods"].items():
                d = result["ap_detail"]["0.5"]
                writer.writerow([name, method, result["n_gt"], d["tp"], d["fp"], d["fn"], d["precision"], d["recall"],
                                 result["table_tp"], result["table_gt"], result["table_point_retention"]])
    print("[S3DIS totals]", json.dumps(report["s3dis_totals"], ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", default=DEFAULT_ROOMS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-volume", type=float, default=0.63)
    args = p.parse_args()
    run(args)
