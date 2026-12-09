# Supervoxel + LCCP 비교 실험

42번의 기하 구조물 제거 뒤 DBSCAN 대신 PCL Supervoxel+LCCP를 적용한다.
51번은 Mask3D의 기존 물체 라벨을 보존하면서 미배정 영역을 보완하는 별도 실험이다.
원본 `objects.npz`나 기본 파라미터는 바꾸지 않는다.

## 준비

현재 호스트의 PCL 1.12.1, Eigen3, g++, pkg-config로 검증했다. PCL 라이브러리는
별도 다운로드나 시스템 변경 없이 이미 설치된 것을 사용했다. Python은 기존 `.venv`를 쓴다.
워크트리의 `data`와 `.venv` 링크는 원래 프로젝트의 데이터·환경을 공유한다.

```bash
bash deploy/lccp/build.sh
```

실행 파일은 Git에서 제외된 `data/lccp_build/lccp`에 생성한다.
native 입력은 XYZ/법선/RGB만 포함한다. 색상 가중치가 0인 기본 조건에서는 색상 차이를 쓰지 않는다.
PCL이 라벨 0으로 표시한 점은 미배정으로 유지하며 입력 좌표 순서와 출력 길이를 검사한다.

## 재실행

아래 명령은 프로젝트 루트에서 실행한다. 기존 48번 DBSCAN 결과가 있어야
입력 해시와 구조물 마스크가 동일한지 대조할 수 있다. 51번은 기존 Mask3D 결과도 필요하다.

```bash
export MPLCONFIGDIR=/tmp/pc2mesh-mpl-cache
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

.venv/bin/python 50_lccp_sweep.py
.venv/bin/python 50_lccp_sweep.py \
  --configs deploy/lccp/relaxed_configs.json --out data/s3dis_lccp_relaxed
.venv/bin/python 51_lccp_fallback.py
.venv/bin/python 51_lccp_fallback.py \
  --min-fallback-points 1000 --out data/s3dis_lccp_fallback_conservative
.venv/bin/python deploy/lccp/summarize.py

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_structure_ablation.py tests/test_mask3d_partition.py \
  tests/test_lccp.py tests/test_lccp_fallback.py
```

결과는 `data/s3dis_lccp_comparison/results.md`와 `comparison.png`에 정리된다.
11개 LCCP 조건에서 최대 22/67개가 통과했다. 보완형은 최대 37/67개로 늘었지만
정답에 대응하지 않는 예측이 늘어 물체 PQ가 낮아졌다. 현재 기본 방식으로 채택하지 않는다.

## 해석

이 방법은 작은 표면 조각들의 법선과 연결 모양으로 분할한다. 붙은 서로 다른 물체의
연결을 끊을 수 있지만, 의자 같은 한 물체도 여러 부품으로 갈라질 수 있다.
정답을 알고 하는 복원이나 물체 종류 분류가 아니다. 법선 방향과 품질에도 영향을 받는다.

평가의 통과 기준은 기존 recall/purity 0.8이다. 추가 정밀도/PQ는 클래스 구분 없는
strict IoU >0.5 매칭을 사용한다. 과반이 void인 예측은 매칭 전에 제외하여
TP+FP가 평가한 예측 수와 일치하게 한다. 공식 AP가 아니며, 기존에 검토한 방을 이용한 탐색 실험이다.

출처: [PCL Supervoxel](https://pointclouds.org/documentation/classpcl_1_1_supervoxel_clustering.html),
[PCL LCCP](https://pointclouds.org/documentation/classpcl_1_1_l_c_c_p_segmentation.html).
실제 API와 동작은 로컬 1.12.1 헤더를 기준으로 확인했다.
