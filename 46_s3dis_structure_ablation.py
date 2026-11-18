"""S3DIS: 구조물 제거와 물체 클러스터링의 실패를 분리해서 비교한다.

baseline: 42번의 기하 규칙으로 구조물 제거.
gt_structure: 정답 ceiling/floor/wall만 제거. 다른 클래스와 미대응 점은 남긴다.
--furniture-only: 추가 진단. 정답 table/chair/sofa/bookcase만 입력에 남긴다.
모든 조건에서 같은 처리된 점, DBSCAN, 조각 필터, 평가 대상 인스턴스를 쓴다.
인스턴스 번호는 채점에만 사용하며 클러스터링에 넘기지 않는다.

정답은 원본 점에서 5 cm 이내 최근접 점으로 옮긴 라벨이다. 미대응 점 수를 보고한다.
평가 기준은 기존 42번과 같다: 300점 이상 정답 가구, recall와 purity가 모두 0.8 이상.
beam/column/window/door/board/clutter는 purity 계산에서 무시하지만 gt_structure
클러스터링 입력에는 남는다. 그러므로 이 조건의 잔여 실패가 전부 가구끼리의 접촉은 아니다.

실행:
  .venv/bin/python 46_s3dis_structure_ablation.py
  .venv/bin/python 46_s3dis_structure_ablation.py --furniture-only
  .venv/bin/python 46_s3dis_structure_ablation.py s3dis_office_1 --out data/ablation_office

기존 objects.npz와 objects.json을 덮어쓰지 않는다. 결과는 data/ 아래에만 저장한다.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from common import DATA_DIR

m42 = importlib.import_module("42_objects")
DEFAULT_ROOMS = ["s3dis_conferenceRoom_1", "s3dis_office_31", "s3dis_office_1",
                 "s3dis_hallway_6", "s3dis_pantry_1"]
CONDITION_NAMES = {"baseline": "Geometry rules", "gt_structure": "GT floor / wall / ceiling",
                   "gt_furniture_only": "GT furniture only (extra diagnostic)"}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gt_structure_labels(class_names):
    """클래스만으로 구조물 마스크를 만든다. 인스턴스 경계는 쓰지 않는다."""
    labels = np.full(len(class_names), m42.SMALL, np.int32)
    for name, code in (("floor", m42.FLOOR), ("wall", m42.WALL), ("ceiling", m42.ROOF)):
        labels[class_names == name] = code
    return labels


def summarize(rows):
    counts = Counter(r["verdict"] for r in rows)
    return dict(total=len(rows), ok=counts["ok"], mixed=counts["섞임"],
                low_recall=counts["쪼개짐"], missing=counts["못 찾음"],
                ok_rate=counts["ok"] / len(rows) if rows else None,
                multiple_fragments=sum(r["fragments"] >= 2 for r in rows))


def evaluate(P, labels, initial, cn, inst, inst_names):
    target = np.isin(cn, m42.S3DIS_OBJECTS)
    base = np.isin(cn, m42.S3DIS_BASE)
    ignore = np.isin(cn, m42.S3DIS_IGNORE)
    unit = np.where(target, inst, -1)
    rows = m42.score_units(labels, unit, ignore, lambda u: inst_names[u])
    for row in rows:
        mine = unit == row["unit"]
        row["input_retained_fraction"] = float((initial[mine] == m42.SMALL).mean())
        row["clustered_fraction"] = float((labels[mine] >= 0).mean())
        if row["best"] >= 0:
            best = labels == row["best"]
            row["best_cluster_classes"] = {str(k): int(v) for k, v in zip(*np.unique(cn[best], return_counts=True))}
            row["best_cluster_instances"] = {
                inst_names[int(k)]: int(v) for k, v in zip(*np.unique(inst[best & target], return_counts=True))}
    removed = initial != m42.SMALL
    metrics = dict(total_points=len(P), clustering_input_points=int((~removed).sum()),
                   gt_structure_points=int(base.sum()), structure_left_in_input=int((base & ~removed).sum()),
                   gt_furniture_points=int(target.sum()), furniture_removed_before_clustering=int((target & removed).sum()),
                   structure_points_in_output=int((base & (labels >= 0)).sum()),
                   furniture_points_in_output=int((target & (labels >= 0)).sum()))
    return dict(summary=summarize(rows), structure=metrics, instances=rows)


def compare_instances(before, after):
    a = {r["unit"]: r for r in before}
    b = {r["unit"]: r for r in after}
    assert a.keys() == b.keys(), "평가 대상 인스턴스가 달라졌다"
    assert all(a[k]["points"] == b[k]["points"] for k in a), "평가 분모가 달라졌다"
    return [dict(unit=k, name=a[k]["name"], before=a[k]["verdict"], after=b[k]["verdict"],
                 recall_before=a[k]["recall"], recall_after=b[k]["recall"],
                 purity_before=a[k]["purity"], purity_after=b[k]["purity"])
            for k in a if a[k]["verdict"] != b[k]["verdict"]]


def run_room(name, out, gap, furniture_only):
    folder = DATA_DIR / name
    paths = [folder / "normals.ply", folder / "raw/gt_points.npz", folder / "prepared_transform.txt"]
    fingerprints = {str(p.relative_to(DATA_DIR)): file_hash(p) for p in paths}
    pcd = o3d.io.read_point_cloud(str(paths[0]))
    P, N = np.asarray(pcd.points), np.asarray(pcd.normals)
    assert len(P) and P.shape == N.shape, f"{name}: 점·법선 입력이 없다"
    cls_names, inst_names, cls, inst = m42.s3dis_labels(P, name)
    cn = np.array(cls_names + ["(unmapped)"])[cls]
    floor, wall, roof, _, _ = m42.split_structure(P, N)
    baseline = np.full(len(P), m42.SMALL, np.int32)
    baseline[roof], baseline[wall], baseline[floor] = m42.ROOF, m42.WALL, m42.FLOOR
    oracle = gt_structure_labels(cn)
    assert np.array_equal(oracle != m42.SMALL, np.isin(cn, m42.S3DIS_BASE))
    masks = {"baseline": baseline, "gt_structure": oracle}
    if furniture_only:
        masks["gt_furniture_only"] = np.where(np.isin(cn, m42.S3DIS_OBJECTS), m42.SMALL, m42.WALL).astype(np.int32)
    results, arrays = {}, {}
    for key, initial in masks.items():
        started = time.perf_counter()
        labels, objects = m42.cluster_nonstructure(P, initial, gap)
        result = evaluate(P, labels, initial, cn, inst, inst_names)
        result.update(clusters=len(objects), elapsed_seconds=round(time.perf_counter() - started, 3))
        if key == "baseline" and (folder / "objects.npz").exists():
            with np.load(folder / "objects.npz") as saved:
                result["matches_saved_labels"] = bool(np.array_equal(labels, saved["labels"]))
        results[key], arrays[key] = result, labels
        stats = result["summary"]
        print(f"{name:26s} {key:20s} {stats['ok']:2d}/{stats['total']:2d} "
              f"mixed={stats['mixed']} low_recall={stats['low_recall']} missing={stats['missing']} "
              f"({result['elapsed_seconds']:.1f}s)", flush=True)
    for key in list(results)[1:]:
        results[key]["changes_from_baseline"] = compare_instances(results["baseline"]["instances"], results[key]["instances"])
    room_result = dict(name=name, input_sha256=fingerprints, total_points=len(P),
                       mapped_points=int((cls >= 0).sum()), unmapped_points=int((cls < 0).sum()), conditions=results)
    np.savez_compressed(out / f"{name}_labels.npz", **arrays)
    (out / f"{name}.json").write_text(json.dumps(room_result, ensure_ascii=False, indent=2))
    assert fingerprints == {str(p.relative_to(DATA_DIR)): file_hash(p) for p in paths}, "실험 중 입력 파일이 바뀌었다"
    return room_result


def draw_summary(rooms, totals, out):
    keys = list(totals)
    labels = [r["name"].removeprefix("s3dis_") for r in rooms] + ["ALL 5 ROOMS" if len(rooms) == 5 else "ALL ROOMS"]
    y = np.arange(len(labels))
    width = 0.72 / len(keys)
    colors = ["#64748b", "#007d9c", "#d18b16"]
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, key in enumerate(keys):
        stats = [r["conditions"][key]["summary"] for r in rooms] + [totals[key]]
        values = [(s["ok_rate"] or 0) * 100 for s in stats]
        yy = y + (i - (len(keys) - 1) / 2) * width
        ax.barh(yy, values, height=width * 0.88, label=CONDITION_NAMES[key], color=colors[i])
        for yp, value, stat in zip(yy, values, stats):
            ax.text(value + 1, yp, f"{stat['ok']}/{stat['total']}", va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 105), xlabel="Instances passing recall >= 0.8 and purity >= 0.8 (%)")
    ax.invert_yaxis()
    ax.set_title("S3DIS structure-removal ablation | same points, DBSCAN and evaluation units", pad=16)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.02, 0.02, "Area_1 selected rooms; table/chair/sofa/bookcase >= 300 points. GT masks are diagnostic, not a deployable method.", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rooms", nargs="*", default=DEFAULT_ROOMS)
    parser.add_argument("--gap", type=float, default=m42.OBJ_GAP)
    parser.add_argument("--furniture-only", action="store_true")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "s3dis_structure_ablation")
    args = parser.parse_args()
    if args.gap <= 0:
        parser.error("--gap 은 양수여야 합니다")
    if not args.out.resolve().is_relative_to(DATA_DIR.resolve()):
        parser.error("실험 결과는 data/ 아래에만 저장합니다")
    args.out.mkdir(parents=True, exist_ok=True)
    rooms = [run_room(name, args.out, args.gap, args.furniture_only) for name in args.rooms]
    totals = {key: summarize([row for room in rooms for row in room["conditions"][key]["instances"]])
              for key in rooms[0]["conditions"]}
    summary = dict(created_at=datetime.now(timezone.utc).isoformat(),
                   parameters=dict(gap=args.gap, dbscan_min_points=m42.DBSCAN_MIN, min_cluster_points=m42.MIN_POINTS,
                                   min_cluster_size=m42.MIN_SIZE, min_evaluation_points=m42.MIN_UNIT_POINTS,
                                   gt_transfer_max_distance=m42.TRUE_DIST, target_classes=m42.S3DIS_OBJECTS,
                                   ignored_scoring_classes=m42.S3DIS_IGNORE),
                   code_sha256={p: file_hash(Path(__file__).parent / p) for p in
                                [Path(__file__).name, "42_objects.py", "34_export.py"]},
                   totals=totals, rooms=rooms)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    draw_summary(rooms, totals, args.out)
    print("TOTAL " + json.dumps(totals, ensure_ascii=False), flush=True)
    print(f"Saved: {args.out}/summary.json, comparison.png", flush=True)


if __name__ == "__main__":
    main()
