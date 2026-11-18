"""Summarize the completed local DBSCAN / Mask3D experiment."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def main():
    sweep = json.loads((DATA / "s3dis_gap_sweep/summary.json").read_text())
    model = json.loads((DATA / "mask3d/voxel_002_final/evaluation.json").read_text())
    ten = next(r for r in sweep["results"] if r["gap"] == 0.1)
    four = next(r for r in sweep["results"] if r["gap"] == 0.04)
    names = [r["name"] for r in ten["rooms"]]
    methods = [("DBSCAN 10cm", ten, "baseline"), ("DBSCAN 4cm", four, "baseline"),
               ("Mask3D, exclusive masks", model, "mask3d_partition"),
               ("Mask3D + within-mask DBSCAN", model, "mask3d_partition_dbscan")]
    for old, new in zip(ten["rooms"], model["rooms"]):
        assert old["name"] == new["name"]
        assert old["input_sha256"][old["name"]+"/normals.ply"] == new["inference"]["input_sha256"]
        assert old["input_sha256"][old["name"]+"/raw/gt_points.npz"] == new["gt_sha256"]
        a = [(r["unit"],r["points"]) for r in old["conditions"]["baseline"]["instances"]]
        b = [(r["unit"],r["points"]) for r in new["conditions"]["mask3d_partition"]["instances"]]
        assert a == b, "Evaluation units changed"
    out = DATA / "mask3d/comparison"
    out.mkdir(exist_ok=True)
    comparison = {title: dict(total=result["totals"][key], rooms={r["name"]:r["conditions"][key]["summary"]
                                                               for r in result["rooms"]})
                  for title, result, key in methods}
    (out / "summary.json").write_text(json.dumps(comparison, indent=2))
    y = np.arange(len(names)+1)
    fig, ax = plt.subplots(figsize=(12,7))
    colors = ["#94a3b8", "#3178a8", "#b58a33", "#00846c"]
    for i, (title, result, key) in enumerate(methods):
        stats = [r["conditions"][key]["summary"] for r in result["rooms"]]+[result["totals"][key]]
        values = [s["ok_rate"]*100 for s in stats]
        yy = y+(i-1.5)*0.19
        ax.barh(yy, values, height=0.17, label=title, color=colors[i])
        for yp, value, s in zip(yy,values,stats):
            ax.text(value+0.8,yp,f"{s['ok']}/{s['total']}",va="center",fontsize=8)
    ax.set(yticks=y, yticklabels=[n.removeprefix("s3dis_") for n in names]+["ALL 5 ROOMS"],
           xlim=(0,112),xlabel="Instances with recall >= 0.8 and purity >= 0.8 (%)")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.11),ncol=2,fontsize=9)
    ax.set_title("Same processed points and 67 furniture instances | S3DIS Area 1",pad=15)
    fig.text(0.02,0.01,"Mask3D: 2cm voxels, confidence 0.5; within-mask DBSCAN 0.6m. Adapted local evaluation, not official AP or field validation.",fontsize=8)
    fig.tight_layout(rect=(0,0.04,1,1))
    fig.savefig(out / "comparison.png",dpi=170)
    plt.close(fig)
    lines = ["# S3DIS 물체 분리 비교", "", "동일한 5개 방·처리된 점·67개 정답 가구. recall/purity 각각 0.8 이상이면 통과.", "",
             "| 방법 | 성공 | 합쳐짐 | 낮은 recall | 못 찾음 |", "|---|---:|---:|---:|---:|"]
    for title,result,key in methods:
        s=result["totals"][key]
        lines.append(f"| {title} | {s['ok']}/67 ({s['ok_rate']*100:.1f}%) | {s['mixed']} | {s['low_recall']} | {s['missing']} |")
    lines += ["", "Mask3D에 인스턴스 내부 DBSCAN을 더하면 24→33개가 통과한다. 기본 DBSCAN 16개, 거리 탐색 최다 22개보다 높지만 모든 방이 개선되지는 않았다.",
              "복도는 0/10개다. 책장 8개를 놓쳤고 나머지 2개도 recall이 약 0.51, 0.44로 낮았다. 작은 사무실은 8/8개, 큰 사무실은 11/31개다.",
              "", "다음 실험은 큰 방·복도의 실패를 원본 마스크, 클래스 예측, confidence 필터 단계로 나누어 확인한 뒤, 겹치는 공간 구획 추론을 검토한다. 크롭 경계에서 같은 물체의 예측을 합치는 절차가 필요하다. 효과는 아직 검증하지 않았다.",
              "", "## 실행과 검증", "", "- Area 1 제외 학습 가중치와 학습 영역 228개 방의 색상 통계를 사용했다. GT는 추론 후 채점에만 사용했다.",
              "- 2cm 복셀, confidence 0.5, 내부 DBSCAN 0.6m/min_points=1. 4cm 복셀 시도는 14/67개로 성능이 떨어졌다.",
              "- 보조 출력 보관 제거, 사용 완료 텐서 해제, query 10개씩 계산, cuDNN 비활성화로 RTX 4050 6GB에서 5개 방을 처리했다. 최대 PyTorch 할당량 3.67GiB는 전체 GPU 사용량과 다르다.",
              "- 최적화 전후 작은 방 3개의 점별 query 배정은 동일했다. raw logits에는 최대 약 0.00114 차이가 있어 비트 단위 동일성은 주장하지 않는다.",
              "- 모든 방의 입력/정답 파일 해시와 평가 대상 인스턴스 번호·점 수가 DBSCAN 실험과 일치한다.",
              "- 겹치는 마스크와 점 순서 복원을 확인하는 테스트 2개가 통과했다. 기존 objects.npz와 DBSCAN 기본값은 바꾸지 않았다.",
              "", "## 해석 범위", "", "기존에 검토한 다섯 방을 사용한 탐색 실험이다. 로컬 데이터는 aligned 버전이며 공식 Mask3D AP 평가와 후처리·환경이 다르다. 공장 데이터에서 같은 효과가 난다는 근거는 아직 없다. 현재 성공률은 별도 거짓 양성 예측 개수를 모두 반영하는 AP 지표가 아니다.",
              "", "실행법: `deploy/mask3d/README.md`. 상세 결과: `data/mask3d/voxel_002_final/evaluation.json`."]
    (out / "results.md").write_text("\n".join(lines)+"\n")
    print(out)


if __name__ == "__main__":
    main()
