"""Overlapping masks and disconnected objects must preserve point ownership."""
import importlib

import numpy as np

m = importlib.import_module("49_mask3d_compare")


def test_structure_competes_with_furniture_and_unknown_stays_unassigned():
    logits = np.full((3, 14), -9.0)
    logits[0, 8] = 9  # chair
    logits[1, 1] = 9  # floor
    logits[2, 13] = 9  # no object
    masks = np.array([[8, 2, 9], [2, 8, 9], [-8, -8, 9]], dtype=np.float32)
    owner, classes, scores = m.partition(logits, masks)
    assert owner.tolist() == [0, 1, -1]
    assert classes[:2].tolist() == [8, 1]
    assert scores[2] < 0.5


def test_inverse_mapping_and_disconnected_parts_keep_all_input_points():
    x = np.linspace(0, 0.25, 101)
    left = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    right = left + [2, 0, 0]
    voxels = np.concatenate((left, right))
    inverse = np.repeat(np.arange(len(voxels)), 2)[::-1]
    points = voxels[inverse]
    owner = np.zeros(len(voxels), dtype=int)
    single = m.to_labels(points, voxels, inverse, owner, np.array([8]), 0)
    split = m.to_labels(points, voxels, inverse, owner, np.array([8]), 0.6)
    assert len(np.unique(single)) == 1
    assert len(np.unique(split)) == 2
    assert (split >= 0).all()
    assert len(np.unique(split[points[:, 0] < 1])) == 1
    assert len(np.unique(split[points[:, 0] > 1])) == 1
    assert split[0] != split[-1]
