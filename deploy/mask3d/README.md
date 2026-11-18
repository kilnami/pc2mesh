# Mask3D 로컬 비교 실험

기존 pc2mesh 가상환경은 유지하고 Docker에서 추론한다. 모델에는
`normals.ply`의 XYZ/RGB만 준다. 정답은 추론이 끝난 뒤 49번 채점에서 읽는다.

## 출처와 조건

- [공식 Mask3D](https://github.com/JonasSchult/Mask3D), commit `11bd5ff94477ff7194e9a7c52e9fae54d73ac3b5`.
- [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine), 공식 README 지정 commit `02fc608bea4c0549b0a7b00ca1bf15dee4a0b228`.
- 공식 S3DIS `area1_from_scratch.ckpt`. `joint_database`는 Area 1을 제외한 다섯 영역을 학습 목록으로 만든다.
- PyTorch 1.13.1 / CUDA 11.6 / Hydra 1.3.2로 구성한 추론 환경이다. 공식 README의 1.12.1 / 11.3 / 1.0.5 환경과 다르다.
- 색상 정규화는 로컬 S3DIS 전체 ZIP의 학습 영역 228개 방에서 공식의 방별 동일 가중치 계산을 재현한다. 평가 Area 1은 제외한다.
- 로컬 데이터는 Aligned Version이다. 공식 작성자는 unaligned v1.2 사용을 밝혔다. 공식 AP 재현 결과로 취급하지 않는다.
- 42번과 같은 처리된 점 순서에 예측을 복원하고 동일한 300점 이상 정답 가구, recall/purity 각각 0.8 기준으로 평가한다.
- 겹치는 마스크는 `instance score × mask probability`가 가장 큰 예측에 배정한다. confidence 0.5와 mask probability 0.5를 결과 확인 전에 고정했다.
- 13개 클래스가 경쟁한 뒤 table/chair/sofa/bookcase만 물체로 남긴다. 100점/15cm 최소 크기 필터는 42번과 같다.
- 기본 분할과 그 내부에 DBSCAN 0.6m/min_points=1을 적용한 결과를 모두 기록한다. 이 단일 소유권 변환은 공식 AP용 후처리와 다르다.

## 실행

프로젝트 루트에서 실행한다. `third_party/Mask3D`, `third_party/MinkowskiEngine`에
위 커밋의 소스와 라이선스를 받아 둔 상태를 전제로 한다.

```bash
docker build -t pc2mesh-mask3d:torch113 -f deploy/mask3d/Dockerfile .
docker build -t pc2mesh-mask3d:torch113-memory2 -f deploy/mask3d/Dockerfile.memory deploy/mask3d

.venv/bin/python deploy/mask3d/compute_color_stats.py \
  /home/wego/Downloads/Stanford3dDataset_v1.2_Aligned_Version.zip \
  --out data/mask3d/Area_1_color_mean_std.json
```

공식 가중치 출처:
[Area 1 from scratch](https://omnomnom.vision.rwth-aachen.de/data/mask3d/checkpoints/s3dis/from_scratch/area1_from_scratch.ckpt).
로컬 경로는 `data/mask3d/checkpoints/area1_from_scratch.ckpt`이다.

```bash
PC2MESH_ROOT="$(pwd)"
mkdir -p data/mask3d/voxel_002_final
docker run --rm --gpus all --network none --cpus 4 --memory 12g \
  --shm-size 1g --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" \
  -v "$PC2MESH_ROOT/data:/data:ro" \
  -v "$PC2MESH_ROOT/deploy/mask3d:/scripts:ro" \
  -v "$PC2MESH_ROOT/data/mask3d/voxel_002_final:/output" \
  pc2mesh-mask3d:torch113-memory2 python /scripts/infer.py --query-chunk-size 10 --disable-cudnn \
  s3dis_pantry_1 s3dis_office_1 s3dis_conferenceRoom_1 s3dis_office_31 s3dis_hallway_6

MPLCONFIGDIR=/tmp/pc2mesh-mpl-cache OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python 49_mask3d_compare.py data/mask3d/voxel_002_final
```

## RTX 4050 6GB에서 검증한 메모리 설정

원본 2cm 추론은 작은 방 3개를 처리했지만 큰 방에서 메모리가 부족했다.
4cm로 바꾼 실행은 완료됐으나 성능이 크게 떨어져 최종 비교에는 사용하지 않는다.
최종 실행은 2cm를 유지하고 다음 변경만 적용했다.

- `patch_memory.py`: 추론에서 쓰지 않는 보조 출력 마스크를 저장하지 않고, 각 단계가 끝나면 사용이 끝난 텐서를 해제한다. 학습 경로는 유지한다.
- `chunk_attention.py`: 서로 독립적인 query 100개를 10개씩 계산한다. 각 query가 보는 전체 key/value와 softmax 범위는 그대로다.
- cuDNN의 임시 작업 공간 확보 오류를 피하도록 cuDNN을 끈다. MinkowskiEngine의 sparse CUDA convolution은 계속 사용한다.

2026-11-18 최종 실행에서 5개 방 모두 성공했고, PyTorch 최대 할당량은 약 3.67GiB였다.
이는 GPU 전체 사용량이나 입출력을 포함한 처리 시간 측정과 구분해야 한다.
원본과 최적화 버전의 작은 방 3개 예측 비교는 `prediction_equivalence.json`에 기록한다.
중간 실험의 OOM 및 라이브러리 오류는 각각의 결과 폴더 `run*.log`에 보관한다.

결과에는 voxel size, 입력/가중치 SHA256, 추론 시간, GPU 할당 메모리의 최댓값을 저장한다.
`objects.npz`와 42번의 기본 설정은 바꾸지 않는다.
