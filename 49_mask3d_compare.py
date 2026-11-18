"""Mask3D 예측을 점별 단일 물체 라벨로 바꿔 기존 recall/purity 기준으로 비교.

공식 AP 재현이 아니다. 메시용 단일 소유권이 필요해서 겹치는 마스크는
instance score * mask probability가 가장 높은 예측에 배정한다.
confidence >= 0.5, mask probability > 0.5를 미리 고정한다.
13개 클래스가 모두 경쟁한 뒤 가구 4개 클래스만 물체로 남긴다.
선택 사항으로 예측 인스턴스 내부를 공식 S3DIS 설정의 DBSCAN 0.6m로 나눈다.
정답은 예측 후 채점에만 읽는다. 300점 이상 정답 가구와 0.8/0.8 기준은 42번과 같다.
"""
import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from common import DATA_DIR

ablation = importlib.import_module("46_s3dis_structure_ablation")
FURNITURE_IDS = (7, 8, 9, 10)
STRUCTURE_IDS = {0: ablation.m42.ROOF, 1: ablation.m42.FLOOR, 2: ablation.m42.WALL}


def partition(class_logits, mask_logits, threshold=0.5):
    """Return a unique query owner per voxel without ground-truth information."""
    prob = np.exp(class_logits - class_logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    classes = prob[:, :-1].argmax(axis=1)
    class_scores = prob[np.arange(len(classes)), classes]
    owner = np.full(len(mask_logits), -1, np.int32)
    best = np.zeros(len(mask_logits), np.float32)
    scores = np.zeros(len(classes))
    for q in range(len(classes)):
        logits = mask_logits[:, q]
        positive = logits > 0
        heat = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        scores[q] = class_scores[q] * heat[positive].sum() / (positive.sum() + 1e-6)
        if scores[q] < threshold:
            continue
        weight = scores[q] * heat
        take = positive & (weight > best)
        owner[take], best[take] = q, weight[take]
    return owner, classes, scores


def to_labels(P, voxel_xyz, inverse, owner, classes, gap):
    labels = np.full(len(P), ablation.m42.SMALL, np.int32)
    voxel_label = np.full(len(owner), ablation.m42.SMALL, np.int32)
    next_id = 0
    for q in np.unique(owner[owner >= 0]):
        ids = np.flatnonzero(owner == q)
        category = int(classes[q])
        if category in STRUCTURE_IDS:
            voxel_label[ids] = STRUCTURE_IDS[category]
        elif category in FURNITURE_IDS:
            if gap > 0:
                cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(voxel_xyz[ids]))
                groups = np.asarray(cloud.cluster_dbscan(eps=gap, min_points=1))
            else:
                groups = np.zeros(len(ids), np.int32)
            for group in np.unique(groups[groups >= 0]):
                voxel_label[ids[groups == group]] = next_id
                next_id += 1
    labels[:] = voxel_label[inverse]
    # Same minimum size/point filters as 42; no ground truth or labels used.
    for i in range(next_id):
        selected = labels == i
        if selected.sum() < ablation.m42.MIN_POINTS or np.ptp(P[selected], axis=0).max() < ablation.m42.MIN_SIZE:
            labels[selected] = ablation.m42.SMALL
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prediction_dir", type=Path)
    p.add_argument("--rooms", nargs="*", default=ablation.DEFAULT_ROOMS)
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()
    assert args.prediction_dir.resolve().is_relative_to(DATA_DIR.resolve())
    assert 0 <= args.threshold <= 1
    rooms = []
    for name in args.rooms:
        path = DATA_DIR / name / "normals.ply"
        P = np.asarray(o3d.io.read_point_cloud(str(path)).points)
        meta = json.loads((args.prediction_dir / f"{name}_inference.json").read_text())
        assert meta["input_sha256"] == ablation.file_hash(path)
        with np.load(args.prediction_dir / f"{name}_raw.npz") as raw:
            assert len(raw["inverse"]) == len(P)
            owner, classes, scores = partition(raw["class_logits"], raw["mask_logits"], args.threshold)
            arrays = {key: to_labels(P, raw["voxel_xyz"], raw["inverse"], owner, classes, gap)
                      for key, gap in (("mask3d_partition", 0), ("mask3d_partition_dbscan", 0.6))}
        np.savez_compressed(args.prediction_dir / f"{name}_labels.npz", **arrays)
        # Read GT only after constructing predictions.
        cls_names, inst_names, cls, inst = ablation.m42.s3dis_labels(P, name)
        cn = np.array(cls_names + ["(unmapped)"])[cls]
        initial = np.full(len(P), ablation.m42.SMALL, np.int32)
        conditions = {key: ablation.evaluate(P, labels, initial, cn, inst, inst_names)
                      for key, labels in arrays.items()}
        room = dict(name=name, inference=meta, conditions=conditions,
                    gt_sha256=ablation.file_hash(DATA_DIR / name / "raw/gt_points.npz"))
        rooms.append(room)
        for key, val in conditions.items():
            print(name, key, json.dumps(val["summary"]), flush=True)
    totals = {key: ablation.summarize([row for room in rooms for row in room["conditions"][key]["instances"]])
              for key in rooms[0]["conditions"]}
    summary = dict(created_at=datetime.now(timezone.utc).isoformat(), threshold=args.threshold,
                   postprocess="Exclusive argmax of instance score * mask probability; optional DBSCAN eps 0.6m, min_points=1",
                   limitation="Adapted inference on processed aligned S3DIS; not reproduction of official Mask3D AP",
                   code_sha256=ablation.file_hash(__file__), totals=totals, rooms=rooms)
    (args.prediction_dir / "evaluation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("TOTAL", json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
