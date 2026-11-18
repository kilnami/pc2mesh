"""Reproduce Mask3D's equal-room RGB statistics, excluding the evaluation area.

Read annotation text directly from an existing S3DIS ZIP; extract nothing.
Matches datasets/preprocessing/s3dis_preprocessing.py compute_color_mean_std.
"""
import argparse
from collections import defaultdict
from itertools import islice
import json
from pathlib import Path
import re
import zipfile

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--exclude-area", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    groups = defaultdict(list)
    rooms = []
    with zipfile.ZipFile(args.archive) as z:
        for name in z.namelist():
            match = re.search(r"(Area_[1-6]/[^/]+)/Annotations/[^/]+\.txt$", name)
            if match and not match[1].startswith(f"Area_{args.exclude_area}/"):
                groups[match[1]].append(name)
        assert groups, "No training annotation files found"
        for room, names in sorted(groups.items()):
            sums, squares = np.zeros(3), np.zeros(3)
            count, bad = 0, 0
            for name in names:
                with z.open(name) as f:
                    while lines := list(islice(f, 100000)):
                        try:
                            rgb = np.loadtxt(lines, usecols=(3, 4, 5), ndmin=2)
                        except ValueError:
                            rows = []
                            for line in lines:
                                try:
                                    values = [float(v) for v in line.split()[3:6]]
                                    if len(values) != 3:
                                        raise ValueError
                                    rows.append(values)
                                except ValueError:
                                    bad += 1
                            rgb = np.asarray(rows).reshape(-1, 3)
                        assert np.isfinite(rgb).all() and ((rgb >= 0) & (rgb <= 255)).all()
                        rgb /= 255.0
                        count += len(rgb)
                        sums += rgb.sum(axis=0)
                        squares += (rgb * rgb).sum(axis=0)
            assert count > 0
            rooms.append(dict(room=room, points=count, skipped_rows=bad,
                              mean=(sums/count).tolist(), second_moment=(squares/count).tolist()))
            print(f"{len(rooms)}/{len(groups)} {room}: {count} points, skipped={bad}", flush=True)
    mean = np.mean([r["mean"] for r in rooms], axis=0)
    std = np.sqrt(np.mean([r["second_moment"] for r in rooms], axis=0) - mean**2)
    result = dict(mean=mean.tolist(), std=std.tolist(), excluded_area=args.exclude_area,
                  source_archive=args.archive.name, formula="Equal room weight, matching official Mask3D preprocessing",
                  source_version_note="Locally available aligned S3DIS; official Mask3D reports using unaligned v1.2",
                  rooms=rooms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != "rooms"}), flush=True)


if __name__ == "__main__":
    main()
