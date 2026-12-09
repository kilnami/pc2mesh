"""Produce the comparison chart and a reproducible LCCP experiment note."""
import importlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
DATA=ROOT/'data'


def main():
    initial=json.loads((DATA/'s3dis_lccp_sweep/summary.json').read_text())
    relaxed=json.loads((DATA/'s3dis_lccp_relaxed/summary.json').read_text())
    fallback=json.loads((DATA/'s3dis_lccp_fallback/summary.json').read_text())
    strict=json.loads((DATA/'s3dis_lccp_fallback_conservative/summary.json').read_text())
    for experiment in (initial,relaxed):
        assert len(experiment['rooms'])==5 and all(s['total']==67 for s in experiment['totals'].values())
    for old,new in zip(fallback['rooms'],strict['rooms']):
        assert old['name']==new['name'] and old['input_sha256']==new['input_sha256']
        for key in ('dbscan_4cm','lccp','mask3d'):
            assert old['conditions'][key]==new['conditions'][key]
    entries=[('DBSCAN 4cm','DBSCAN 4cm',fallback['totals']['dbscan_4cm']),
             ('LCCP best of 11','LCCP 최다 통과 조건',fallback['totals']['lccp']),
             ('Mask3D + DBSCAN','Mask3D+내부 DBSCAN',fallback['totals']['mask3d']),
             ('Mask3D + LCCP fallback >=100pt','LCCP 보완 ≥100점',fallback['totals']['fallback']),
             ('Mask3D + LCCP fallback >=1000pt','LCCP 보완 ≥1000점',strict['totals']['fallback'])]
    out=DATA/'s3dis_lccp_comparison'; out.mkdir(exist_ok=True)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5.5),sharey=True,gridspec_kw={'width_ratios':[1,1.2]})
    y=np.arange(len(entries)); colors=['#73869a','#d39a48','#00846c','#6687c1','#8e72b1']
    for i,(name,_,row) in enumerate(entries):
        s,q=row['summary'],row['prediction_quality']
        ax.barh(i,s['ok'],color=colors[i]); ax.text(s['ok']+.7,i,f"{s['ok']}/67",va='center')
        bx.barh(i,100*q['pq'],color=colors[i]); bx.text(100*q['pq']+.7,i,f"{q['pq']:.3f} | FP {q['fp']}",va='center')
    ax.set(yticks=y,yticklabels=[r[0] for r in entries],xlim=(0,45),xlabel='Passing GT instances (recall/purity >=0.8)')
    bx.set(xlim=(0,85),xlabel='Class-agnostic object PQ (%)')
    ax.invert_yaxis()
    for a in (ax,bx):
        a.spines[['top','right']].set_visible(False); a.grid(axis='x',alpha=.2); a.set_axisbelow(True)
    fig.suptitle('LCCP reduces merging, but produces extra object fragments',fontsize=13)
    fig.text(.02,.015,'Same 5 inspected rooms / 67 GT instances. PQ: micro-aggregated, IoU >0.5, majority-void predictions excluded before matching. Not official AP.',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.95)); fig.savefig(out/'comparison.png',dpi=170); plt.close(fig)
    (out/'summary.json').write_text(json.dumps({name:row for name,_,row in entries},indent=2))
    lines=['# Supervoxel + LCCP 실험 결과','',
           '결론: LCCP 단독 교체는 추천하지 않는다. Mask3D 미배정 영역 보완은 일부 물체를 더 찾지만 FP가 증가하고 물체 PQ가 낮아졌다. 현재 기본 처리 방식은 유지한다.','',
           '| 방법 | 통과/67 | 합쳐짐 | 낮은 recall | 2개 이상 조각 | 예측 정밀도 | FP | 물체 PQ |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for _,name,row in entries:
        s,q=row['summary'],row['prediction_quality']
        lines.append(f"| {name} | {s['ok']} | {s['mixed']} | {s['low_recall']} | {s['multiple_fragments']} | {q['precision']:.1%} | {q['fp']} | {q['pq']:.3f} |")
    lines += ['', '## 시험 조건', '',
              '- 기존 구조물 제거와 점 순서, 조각 필터(100점·최대 폭 15cm)를 유지했다. 각 방의 입력/정답 파일 해시와 평가 대상 번호·점 수를 기존 DBSCAN 결과와 대조했다.',
              '- PCL 1.12.1 Supervoxel+LCCP. 기존 법선을 그대로 공급하고 단일 카메라 좌표 변환은 끈다. 새 모델 학습이나 정답 기반 분할은 하지 않는다.',
              '- 첫 6개 조건: 복셀 2/4cm × seed 간격 10/20/30cm. concavity 10도, smoothness 0.1, 작은 segment 병합 0, 색상 가중치 0. 최대 18/67개.',
              '- 후속 5개 조건: 4cm/10cm에서 작은 segment 병합 3, concavity 30도, smoothness 1을 각각 또는 함께 시험하고 색상 가중치 0.2도 비교했다.',
              '- 11개 중 최다 통과는 복셀 4cm / seed 10cm / concavity 30도 / smoothness 1 / min_merge 3 / 색상 0의 22/67개다. 같은 설정에 색상을 추가한 결과는 20/67개다.',
              '- min_merge는 점 개수가 아니라 supervoxel 개수 기준이며, smoothness는 PCL의 무차원 허용 계수다.',
              '- 보완 규칙: LCCP 후보의 80% 이상이 Mask3D 미배정이면 미배정 부분만 추가한다. 기존 Mask3D 물체의 점별 라벨은 수정하지 않는다. 최소 후보 100점과 1000점을 각각 시험했다.',
              '', '## 측정값을 읽는 방법', '',
              '- 통과: 기존 42번의 recall/purity 각각 0.8 이상. 정답 가구 하나의 점을 10% 이상 포함한 예측이 두 개 이상이면 여러 조각으로 기록한다. 낮은 recall이 항상 조각남을 뜻하지는 않는다.',
              '- 정밀도/FP/PQ: 클래스 구분 없는 물체 평가, strict IoU >0.5. 정답 불명 영역이 절반을 넘는 예측은 매칭 전에 제외한다. 대상은 300점 이상 정답 가구이고 beam/column/window/door/board/clutter 등은 void다.',
              '- PQ는 방별 평균이 아니라 전체 TP/FP/FN과 매칭 IoU 합으로 계산한다. 공식 Mask3D AP와 다르다. 따라서 기존 보고서의 다른 평가 설정 숫자와 직접 비교하지 않는다.',
              '- 보완 100점 조건은 통과를 33→37개로 늘렸지만 FP가 14→42개, PQ가 0.584→0.500으로 악화됐다. 1000점 조건도 통과 36개, FP 27개, PQ 0.546으로 기본 Mask3D+후처리를 넘지 못했다.',
              '', '## 범위와 검증', '',
              '이미 검토한 5개 방에서 조건을 탐색했으므로 독립 검증 성능으로 해석하지 않는다. 공장 데이터 개선은 입증하지 않았다. 실험 코드는 현재 codex/mask3d-evaluation 워크트리에만 추가했고 기존 알고리즘의 기본값은 바꾸지 않았다.',
              '', '검증: 점 순서·구조물·미배정 라벨 보존, 떨어진 표면 분리, Mask3D 라벨 보존, 작은 후보 제외, void 예측의 TP/FP 처리 및 기존 관련 회귀 테스트 총 7개 통과.',
              '', '실행 방법: `deploy/lccp/README.md`. 상세 JSON은 `data/s3dis_lccp_sweep/`, `data/s3dis_lccp_relaxed/`, `data/s3dis_lccp_fallback/`, `data/s3dis_lccp_fallback_conservative/`에 있다.']
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    sweep=importlib.import_module('50_lccp_sweep')
    sweep.draw_summary(initial,DATA/'s3dis_lccp_sweep')
    sweep.draw_summary(relaxed,DATA/'s3dis_lccp_relaxed')
    print(out)


if __name__=='__main__': main()
