"""동일한 S3DIS 점·마스크·평가 단위를 유지하며 DBSCAN 거리만 비교한다.

이미 살펴본 5개 방을 이용한 탐색 실험이며 독립 검증 성능이 아니다.
기존 objects.npz와 42번의 기본 거리값은 바꾸지 않는다.

실행: .venv/bin/python 48_s3dis_gap_sweep.py
"""
import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path

import numpy as np

from common import DATA_DIR

ablation = importlib.import_module("46_s3dis_structure_ablation")
plt = ablation.plt


def draw(results, out):
    keys = list(results[0]["totals"])
    x = np.array([r["gap"] * 100 for r in results])
    fig, axes = plt.subplots(1, len(keys), figsize=(14, 4.8), sharey=True)
    colors = {"ok": "#00877a", "mixed": "#dd8444", "low_recall": "#7d72b6", "missing": "#64748b"}
    for ax, key in zip(axes, keys):
        for metric, color in colors.items():
            values = [r["totals"][key][metric] for r in results]
            ax.plot(x, values, marker="o", label=metric.replace("_", " "), color=color)
            if metric == "ok":
                for xx, yy in zip(x, values):
                    ax.annotate(str(yy), (xx, yy), xytext=(0, 7), textcoords="offset points", ha="center")
        ax.set(title=ablation.CONDITION_NAMES[key], xlabel="DBSCAN radius (cm)", xticks=x, ylim=(0, 70))
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Ground-truth furniture instances")
    axes[-1].legend(loc="upper right")
    fig.suptitle("S3DIS Area_1: radius sweep on 5 previously inspected rooms", fontsize=13)
    fig.text(0.02, 0.02, "67 fixed evaluation instances; pass = recall and purity >= 0.8. GT masks are diagnostics. This is not held-out validation.", fontsize=9)
    fig.tight_layout(rect=(0, 0.055, 1, 0.95))
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaps", type=float, nargs="+", default=[0.04, 0.06, 0.08, 0.10, 0.12])
    parser.add_argument("--out", type=Path, default=DATA_DIR / "s3dis_gap_sweep")
    args = parser.parse_args()
    if any(not np.isfinite(g) or g <= 0 for g in args.gaps) or len(set(args.gaps)) != len(args.gaps):
        parser.error("거리는 서로 다른 양수여야 합니다")
    if not args.out.resolve().is_relative_to(DATA_DIR.resolve()):
        parser.error("실험 결과는 data/ 아래에만 저장합니다")
    args.out.mkdir(parents=True, exist_ok=True)
    results, reference = [], None
    for gap in sorted(args.gaps):
        out = args.out / f"gap_{gap:g}m"
        out.mkdir(exist_ok=True)
        rooms = [ablation.run_room(name, out, gap, True) for name in ablation.DEFAULT_ROOMS]
        signature = {
            room["name"]: {
                "inputs": room["input_sha256"],
                "units": [(row["unit"], row["points"]) for row in room["conditions"]["baseline"]["instances"]],
            } for room in rooms
        }
        if reference is None:
            reference = signature
        assert signature == reference, "거리 조건 사이에 입력 또는 평가 대상이 바뀌었다"
        totals = {key: ablation.summarize([row for room in rooms for row in room["conditions"][key]["instances"]])
                  for key in rooms[0]["conditions"]}
        results.append(dict(gap=gap, totals=totals, rooms=rooms))
        print(f"GAP {gap:g} m TOTAL " + json.dumps(totals), flush=True)
        summary = dict(created_at=datetime.now(timezone.utc).isoformat(),
                       evaluation="Exploratory sweep on previously inspected rooms, not held-out validation",
                       parameters=dict(gaps=sorted(args.gaps), dbscan_min_points=ablation.m42.DBSCAN_MIN,
                                       min_cluster_points=ablation.m42.MIN_POINTS, min_cluster_size=ablation.m42.MIN_SIZE,
                                       min_evaluation_points=ablation.m42.MIN_UNIT_POINTS,
                                       target_classes=ablation.m42.S3DIS_OBJECTS),
                       code_sha256={p: ablation.file_hash(Path(__file__).parent / p) for p in
                                    [Path(__file__).name, "46_s3dis_structure_ablation.py", "42_objects.py", "34_export.py"]},
                       completed_gaps=len(results), results=results)
        (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    draw(results, args.out)
    print(f"Saved: {args.out}/summary.json, comparison.png", flush=True)


if __name__ == "__main__":
    main()
