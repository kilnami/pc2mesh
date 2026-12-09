# RGB와 다중 시점 기반 물체 분리 대안

## 현재 데이터로 바로 적용할 수 있는가

### Takeaway
현재 작업 폴더에서 확인한 입력으로는 RGB-D 다중 시점 방법을 바로 재현하기 어렵다. 점마다 RGB가 있는 점군과 실제 촬영된 RGB-D 프레임·보정 정보는 다른 입력이다.

### Cited Findings
- 2026-11-18 읽기 전용 파일 조사: `data/s3dis_office_1`과 `data/s3dis_conferenceRoom_1`은 각 18개 파일이며 점군, GT, 변환 행렬, 가상 센서 및 결과 그림으로 구성된다. 두 방에서 실제 RGB-D 프레임, 카메라 내부행렬, 프레임별 pose를 찾지 못했다. Factory 폴더 1,941개 파일 중 이미지 검색 결과도 생성 텍스처와 Gazebo/결과 그림이었다. 모든 컴퓨터 저장소를 조사한 것은 아니다. — 로컬 관찰: `/home/wego/pc2mesh/data/s3dis_office_1`, `/home/wego/pc2mesh/data/s3dis_conferenceRoom_1`, `/home/wego/pc2mesh/data/factory`.
- OpenMask3D의 직접 장면 실행은 점군 외에 color/depth/pose/intrinsic 폴더를 요구한다. — [공식 저장소](https://github.com/OpenMask3D/openmask3d)
- MaskClustering은 RGB-D 스캔과 재구성 점군에서 시점 간 검증으로 2D 마스크를 3D 인스턴스로 병합한다. 제공 데이터 구조에도 RGB, depth, pose, intrinsic이 있다. — [공식 저장소](https://github.com/PKU-EPIC/MaskClustering)

### Inferences
- 현 시점의 즉시 실험은 점군 전용 모델/기존 Mask3D 처리 개선이 더 적합하다. RGB 보완은 원 촬영 데이터 확보 여부를 확인한 뒤 추진해야 한다.
- `virtual_sensors.npy`는 이번 파이프라인의 가상 센서 후보이며 실제 RGB-D 프레임 pose가 존재한다는 증거가 아니다.
- 점군 렌더링은 가능하더라도 실제 사진의 경계·질감·가림 정보를 복원하지 못하므로 원 논문의 RGB-D 실험과 동등하게 취급하면 안 된다.

### Gaps
- 다른 디렉터리/외부 저장소에 원 촬영 프레임이 있는지는 확인하지 않았다.
- 새 후보를 실행하지 않았으며 6GB GPU에서의 메모리/성능은 미측정이다.

## 입력을 갖춘다면 어떤 다중 시점 방법이 적합한가

### Takeaway
장기 후보는 MaskClustering 또는 Open3DIS처럼 2D에서 얻은 경계로 새 3D 물체 후보를 만드는 방식이다. Any3DIS는 과분할을 직접 겨냥하지만 공식 재현 코드 상태 때문에 우선순위를 낮춘다.

### Cited Findings
- **MaskClustering (CVPR 2024)**: 공식 코드와 CropFormer 체크포인트 링크가 있다. PyTorch 2.0/CUDA 11.8 예시, PyTorch3D 및 full pipeline의 Detectron2/CropFormer/OpenCLIP 설치가 안내된다. 공개 시간 측정은 RTX3090 기준이고 6GB 보장은 없다. 조회한 저장소에서 명시적 최상위 LICENSE는 확인하지 못했다. — [공식 코드와 실행 지침](https://github.com/PKU-EPIC/MaskClustering)
- **Open3DIS (CVPR 2024)**: 2D 마스크와 3D superpoint를 결합하여 새 3D 후보를 만들고 기존 3D 후보와 통합한다. — [공식 프로젝트](https://open3dis.github.io/)
- Open3DIS 코드는 S3DIS/ScanNet200/Replica 등을 지원하며 3D segmenter는 ISBNet, 2D는 SAM/GroundingDINO 등을 지원한다. — [공식 저장소](https://github.com/VinAIResearch/Open3DIS)
- 설치 예시는 Python3.8, PyTorch1.12.1, CUDA11.3, spconv, torch-scatter, Detectron2, 수정된 GroundedSAM, ISBNet CUDA 연산을 요구한다. RGB-D 시퀀스에서 2D 마스크 추출→3D 인스턴스 생성 단계가 명시된다. — [설치](https://github.com/VinAIResearch/Open3DIS/blob/main/docs/INSTALL.md), [실행](https://github.com/VinAIResearch/Open3DIS/blob/main/docs/RUN.md)
- **Any3DIS (CVPR 2025)**: SAM2로 RGB-D 시퀀스의 물체 마스크를 추적하고 3D superpoint 후보를 최적화하여 과분할/중복 후보를 줄이는 방법이다. 공식 프로젝트 페이지의 코드 링크는 현재 명시적으로 `Code (Unofficial)`이다. — [공식 프로젝트](https://any3dis.github.io/)
- **SAMPro3D (3DV 2025)**: 학습 없이 3D prompt를 여러 RGB-D 영상에 투영하고 마스크를 통합한다. 공식 권장 GPU 메모리는 약 8,000MB이며 저장공간/I/O 부담도 안내된다. 코드 라이선스는 Apache2.0. — [공식 저장소](https://github.com/GAP-LAB-CUHK-SZ/SAMPro3D)
- SAMPro3D 기본 체크포인트는 SAM ViT-H이며 ViT-L/ViT-B로 바꾸는 옵션도 공식 안내된다. 작은 모델이 6GB에서 전체 파이프라인을 보장한다는 뜻은 아니다. — [설치 문서](https://github.com/GAP-LAB-CUHK-SZ/SAMPro3D/blob/main/installation.md)

### Inferences
- MaskClustering은 기하의 거리·법선만으로 합치는 LCCP와 달리 여러 영상의 물체 경계를 근거로 삼으므로 붙은 의자/책상을 구분할 새로운 정보를 제공한다. 이것이 적합성의 이유이지 현재 프로젝트에서 성능 향상이 입증됐다는 뜻은 아니다.
- Open3DIS는 기존 3D 후보를 살리고 2D로 놓친 후보를 추가한다는 점에서 현재 목표와 맞지만 설치/실행 구성은 더 복잡하다.
- Any3DIS의 추적은 프레임마다 마스크가 잘게 바뀌는 문제를 줄이려는 설계다. 공식 코드/6GB 재현성을 확인하기 전 즉시 도입안으로 추천하지 않는다.

### Gaps
- 세 방법의 현재 67개 물체 PQ 개선 수치는 없다. 공식 AP와 로컬 PQ는 직접 비교하지 않는다.
- MaskClustering/Open3DIS 전체 코드·종속 모델 가중치의 재배포/상업 이용 조건을 모두 검토한 것은 아니다. 데이터 확보 전 다운로드나 설치하지 않았다.

## 이름이 비슷하지만 이번 문제에 맞지 않는 것은 무엇인가

### Takeaway
OpenMask3D/OpenIns3D의 언어 인식 기능을 추가하는 것과 물체 마스크 자체를 더 잘 나누는 것은 구분해야 한다. Meta SAM 3D Objects는 사진에서 3D 모양을 생성하는 모델이며 기존 LiDAR 점들을 정확히 분리하는 대체재가 아니다.

### Cited Findings
- OpenMask3D는 먼저 예측한 클래스 비의존 3D 마스크에 다중 시점 CLIP 특징을 모은다. SAM은 영상 crop/특징 추출에 활용되며 출력의 뼈대는 기존 3D 마스크다. 메모리 절약 옵션은 있으나 6GB 보장은 없다. — [공식 코드](https://github.com/OpenMask3D/openmask3d), [프로젝트 설명](https://openmask3d.github.io/)
- OpenIns3D는 색 점군을 가상 시점으로 렌더링하는 Snap/Lookup 경로가 있지만 mask proposal model은 Mask3D에서 수정한 모델이다. 코드 MIT, 공개 ScanNet200 mask checkpoint 안내가 있다. — [공식 저장소](https://github.com/Pointcept/OpenIns3D)
- Pointcept의 2023 **SAM3D: Segment Anything in 3D Scenes**는 RGB 이미지뿐 아니라 depth, intrinsics, pose를 읽는 3D lifting 방식이다. — [공식 코드](https://github.com/Pointcept/SegmentAnything3D/blob/main/sam3d.py)
- Meta의 **SAM 3D Objects**는 단일 영상에서 geometry/texture/layout을 재구성하는 생성 모델이다. 위 SAM3D와 별개다. — [Meta 공식 저장소](https://github.com/facebookresearch/sam-3d-objects)

### Inferences
- 현재 목적이 책상 두 개를 정확히 나누는 것이라면 OpenMask3D의 이름 검색이나 OpenIns3D의 Snap 단계를 붙이는 것만으로 합쳐진 마스크를 고친다고 기대해서는 안 된다.
- 공장 물체의 미관측 면을 생성하는 작업은 별도의 모델링 목표일 수 있지만 관측 LiDAR 기반 분할 정확도와 동일하지 않다.

### Gaps
- 위 방법들을 현재 데이터에 실행하지 않았다. 모델 이름/논문 순위만으로 현재 Mask3D보다 낫다고 결론내릴 근거는 없다.
