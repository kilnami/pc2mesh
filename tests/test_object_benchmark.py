"""Retention of points must not be confused with correct instance separation."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_merged_objects_keep_points_but_fail_instance_matching():
    benchmark = importlib.import_module("54_benchmark_objects")
    gt_ids = np.r_[np.zeros(400, int), np.ones(400, int), np.full(300, -1)]
    floor = gt_ids < 0
    gt = dict(inst=gt_ids, void=np.zeros(len(gt_ids), bool), names=["table_0", "chair_1"],
              stuff=dict(floor=floor, wall=np.zeros(len(gt_ids), bool), ceiling=np.zeros(len(gt_ids), bool)))
    perfect = benchmark.measure(gt_ids, gt)
    assert perfect["ap_detail"]["0.5"]["tp"] == 2
    assert perfect["table_tp"] == 1
    merged = np.where(floor, -1, 0)
    result = benchmark.measure(merged, gt)
    assert result["ap_detail"]["0.5"]["tp"] == 0
    assert result["table_tp"] == 0
    assert result["table_point_retention"] == 1
    assert result["instances"][0]["best_iou"] == pytest.approx(0.5)
