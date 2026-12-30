# pc2mesh run

부르는 쪽 (플랫폼)이 스크립트 다섯 개를 차례로 부르는 대신, 명령 하나를 부르고 결과 폴더 하나를 읽게 하는 껍데기다.
번호 스크립트 (31, 32, 42, 43, 38번)는 고치지 않고 그대로 부른다. 계약은 아직 합의 전이라 이름과 형식은 바뀔 수 있다.

```
python -m pc2mesh run --input <점군> --work <작업 폴더> --out <결과 폴더> --config <설정.json> [--world-name <월드 이름>]
python -m pc2mesh validate <월드 묶음 폴더> [--budget warn|error]
python -m pc2mesh check --config <설정.json>
```

저장소 맨 위에서, open3d 가 있는 파이썬 (`.venv/bin/python`)으로 돌린다.

## run

`31 → 32 → [42 → 43] → 38` 번을 돌리고 나온 월드 묶음을 검사한다.

| 인자 | 뜻 |
|---|---|
| `--input` | 점군 파일 (.e57 .ply .pcd .las .xyz .txt). 읽기만 한다. 작업 폴더와 결과 폴더 밖에 있어야 한다 |
| `--work` | 작업 폴더. 중간 결과 (`data/<이름>/`)가 여기에 생긴다. 없거나, 비어 있거나, 앞선 run 이 쓰던 폴더여야 한다. 부르는 쪽이 통째로 지운다. 폴더 하나에 run 하나 |
| `--out` | 결과 폴더. 없거나 비어 있어야 한다. `result.json` 과 `world/` 가 생긴다. 작업 폴더와 서로 밖에 있어야 한다 |
| `--config` | 설정 파일 (`pc2mesh_config/v1`) |
| `--world-name` | `world.sdf` 의 월드 이름. 영문으로 시작하고 영문·숫자·밑줄만 100자까지. 비우면 `<입력 파일 이름>_world` |

- 표준 출력에는 진행 줄만 나온다. 한 줄에 JSON 하나다: `{"progress": 0.61, "stage": "tiles", "done": 1, "total": 4}`.
  `progress` 는 줄어들지 않고 `{"progress": 1.0, "stage": "done"}` 으로 끝난다. 단계 이름은 `prepare normals segment objects tiles validate` 다.
- 스크립트의 출력은 모두 표준 오류로 간다. 실패하면 사유가 표준 오류의 마지막 줄에도 나온다. 두 출력은 로캘과 상관없이 UTF-8 이다.
- 끝나는 값은 0 (성공), 1 (단계가 실패), 2 (시작할 때 검사에서 걸림) 이다. SIGTERM 으로 멈추면 143 이다.
- 스크립트는 `common.DATA_DIR` 아래에 쓴다. run 은 스크립트를 부를 때 환경 변수 `PC2MESH_DATA_DIR` 로 `<작업 폴더>/data` 를 줘서
  저장소에는 아무것도 쓰지 않는다. 이 변수가 없으면 (스크립트를 손으로 돌리면) 전처럼 저장소의 `data/` 다.
- 성공은 `result.json` 을 다 쓴 뒤에 정한다. 못 쓰면 1 로 끝나고 진행 줄의 1.0 도 나오지 않는다.
- 작업 폴더에는 `.pc2mesh-run.lock` 이 남는다. run 이 쓰는 폴더라는 표시이고, 다시 돌릴 때 이 표시가 있는 폴더의 중간 결과만 지운다.
  도는 동안은 운영체제의 파일 잠금을 쥔다. run 만 강제로 죽고 스크립트가 남아 있으면 스크립트가 끝날 때까지 잠겨 있다.
- SIGTERM 을 받으면 돌던 스크립트와 그 스크립트가 띄운 프로세스 (32번의 GPU 파이썬)까지 내리고 끝난다. 8초 안에 안 끝난 것은 강제로 끝낸다.
- `PC2MESH_GPU_PYTHON` 환경 변수는 읽지 않는다. GPU 파이썬은 설정의 `gpu.python` 에서만 온다.

### 설정

`schema` 만 적으면 스크립트를 인자 없이 돌린 것과 같다. 모르는 키나 값은 시작할 때 실패한다. 키와 기본값은 `config.py` 의 `SPEC` 에 있다.

```json
{
  "schema": "pc2mesh_config/v1",
  "objects": {"enabled": true},
  "world": {"gazebo": "harmonic"},
  "gpu": {"python": "/path/to/torch-venv/bin/python"}
}
```

| 섹션 | 키 |
|---|---|
| `prepare` | `voxel` `up` `scale` |
| `normals` | `sensor_height` `radius` `scene` `final` |
| `segment` | `cam_spacing` `max_views` `cam_height` `min_views` `min_coverage` (SAM 3), `gap` (기하 방식) |
| `objects` | `enabled` `method` (`sam3`, `geometry`) `min_points` `reflection` |
| `tiles` | `tile_size` `grid` `overlap` `depth` `density_quantile` `floor_patch` `wall_skirt` `floor_support` `texture_px` `texture_color` (`vertex`, `scan`) `fill_visual` `visual_total` `collision_total` |
| `world` | `gazebo` (`fortress`, `harmonic`) |
| `validation` | `budget` (`warn`, `error`). 예산을 넘은 묶음을 경고로 둘지 실패로 할지 |
| `libraries` | `tangent` `simplify` `meshfix` (지금은 `open3d` 만) |
| `gpu` | `python` (torch·CUDA 가 있는 파이썬. 비우면 보이는 센서 찾기를 CPU 로 한다) |
| `run` | `tile_workers` (동시에 만들 타일 수. 기본 1 = 차례로) |

`tiles.density_quantile` 을 비우면 물체를 뺄 때 0.01, 아니면 0.05 다. `result.json` 의 `config` 에는 정해진 값이 남는다. `objects.method` 가 `sam3` 이면 `gpu.python` 이 있어야 한다.

`tiles.texture_color` 가 `scan` 이면 꼭짓점 색 대신 원본 점의 색을 텍스처에 칠하고 보기용 삼각형을 줄인다 (타일과 물체 둘 다). 31번이 촘촘한 색 점군을 작업 폴더에 하나 더 저장한다.

`tiles.fill_visual` 을 `true` 로 하면 보기용 메시의 빈 곳을 메운다 (기본 `false`). 바닥 구멍에 둘레 바닥 색의 패치를 깔고, 벽과 물체를 뒤에서 봐도 보이게 뒤집은 면을 한 벌 더 넣는다. 보기용 삼각형이 두 배가 되고 충돌용은 그대로다. 벽의 구멍과 문·창에는 새 면을 만들지 않는다.

`objects.reflection` 을 켜면 따로 뺀 물체가 은은하게 반사한다. 종류별 거칠기와, 스캔 색으로 만든 환경맵 한 장을 물체 모델마다 넣는다. `world.gazebo` 가 `harmonic` 이어야 하고, 색이 없는 점군에는 쓸 수 없다. `objects.enabled` 가 꺼져 있으면 반사도 꺼지고, `result.json` 의 `config` 에도 `false` 로 남는다. 그림 한 장을 모든 물체가 같이 쓰므로 그늘에서도 조금 빛나고, 움직이는 사람과 로봇은 비치지 않는다. 책상류와 화분은 무광으로 둔다 (윗면에 얼룩이 생기고 잎이 뿌옇게 뜬다). 메시와 충돌은 그대로다.

`run.tile_workers` 는 38번의 `--tile-workers` 로 간다. 상한이 없으니 남은 메모리에 맞춘다: 15 m 타일 4개인 사무실 스캔에서 타일 하나가 최대 약 3.8 GB 를 썼다.

### result.json

성공하든 실패하든 결과 폴더에 남는다 (`pc2mesh_result/v1`).

```json
{
  "schema": "pc2mesh_result/v1",
  "ok": true,
  "error": null,
  "pc2mesh": {"version": "0.1.0", "commit": "…", "dirty": false},
  "input": {"name": "scan.ply", "bytes": 148958241, "sha256": "…"},
  "config": {"…": "기본값까지 채운, 실제로 쓴 설정"},
  "libraries": {"tangent": {"name": "open3d", "version": "0.20.0"}},
  "seconds": 1037.2,
  "stages": [{"id": "tiles", "state": "done", "seconds": 541.0, "metrics": {"tiles": 4}, "items": [{"id": "f1_struct_x0y0", "seconds": 142}]}],
  "world": {"dir": "world", "name": "scan_world", "tiles": 4, "objects": 12},
  "warnings": [{"code": "tiles.collision_fit", "stage": "tiles", "message": "…"}]
}
```

- 실패하면 `ok` 가 false 이고 `error` 에 `{stage, code, message}` 가 있다. 시작할 때 검사에서 걸리면 `stage` 가 `check` 다.
- 실패한 단계까지의 `stages` 는 남는다. 단계의 `state` 는 `done` 이나 `failed` 다.
- 실패 코드는 `<단계>.<이름>` 꼴이다: 스크립트가 0 이 아닌 값으로 끝나면 `<단계>.exit`, 검사에서 걸리면 `validate.<규칙>` (예: `validate.model_mesh`),
  색이 없는 점군에 SAM 3 를 켜면 `prepare.no_colors`, 껍데기 안의 오류면 `<단계>.internal`, 취소면 `cancelled` 다.
- 경고 코드: `normals.gpu_fallback`, `objects.none`, `tiles.visual_fit`, `tiles.collision_fit`, `validate.tiles_seam`, `validate.budget_visual`·`budget_collision`·`budget_texture`·`budget_world`.
- `tiles.visual_fit` 과 `tiles.collision_fit` 은 38번의 두 기준 (벗어난 거리, 바닥 구멍) 가운데 하나를 못 맞췄다는 뜻이다. 어느 쪽인지는 38번이 알려 주지 않는다 (표준 오류의 줄이기 표에서 볼 수 있다).

## validate

월드 묶음 (38번이 `tiles/` 에 쓰는 폴더)이 계약에 맞는지 본다. 기준 숫자와 재는 법은 플랫폼의 메시 가져오기와 같다.

| 종류 | 보는 것 | 결과 |
|---|---|---|
| 파일 | `world.sdf` 가 읽히고 include 마다 `models/` 에 모델이 있다 | 실패 |
| 타일 표 | `tiles.json` 이 `world_tiles/v1` 이고 (정한 필드만), 타일마다 월드에 한 번 배치된다 | 실패 |
| 모델 | 모델 폴더의 파일이 다 있고, 메시의 면이 있는 꼭짓점·법선만 가리키고, 좌표가 유한한 수이고, 충돌 OBJ 에 법선 (vn) 이 있고, 텍스처가 JPEG 다 | 실패 |
| 예산 | 모델 하나의 보기용 100만·충돌용 10만 삼각형, 텍스처 긴 변 8192 px, 월드 보기용 합 3,000만 | `budget` 이 `warn` (기본)이면 경고, `error` 면 실패 |
| 타일 경계 | 메시가 `bounds` 를 0.10 m 넘지 않고, 이웃 타일의 `bounds` 가 겹치거나 벌어지지 않는다 (0.01 m) | 실패 |
| 바닥 이음매 | 이웃 타일 사이 경계 띠의 바닥 덮임이 안쪽 띠의 0.5 배 이상이다 | 경고 |

충돌용 삼각형은 `collision.obj` 의 면을 그대로 센다. 바닥 패치와 벽 치마를 더한 뒤의 수다.
문제는 표준 오류에 한 줄씩, 결과는 표준 출력에 JSON 으로 나온다. 실패가 없으면 0, 있으면 1, 폴더가 없으면 2 로 끝난다.

## check

`run` 이 시작할 때 하는 검사만 한다 (설정, 스크립트, 라이브러리, GPU 파이썬). 문제가 없으면 0, 있으면 2 로 끝난다.
`gpu.python` 이 있으면 쓰지 않을 설정이어도 torch (CUDA) 를 돌려 본다.

## 아직 하지 않는 것

- 계산은 그대로다. 기본 설정으로는 빨라지지 않는다 (`run.tile_workers` 를 2 이상으로 주면 38번이 빨라진다). `libraries` 는 `open3d` 만 받는다.
- 스크립트 머리의 상수 (`LOS_CANDIDATES` 같은 것)는 설정으로 바꿀 수 없다. 스크립트를 고쳐야 넘길 수 있다.
- 단계 안의 진행 (타일, 물체, SAM 3 그림 수)은 스크립트의 출력 글에서 읽는다. 글이 바뀌면 단계 안의 진행만 안 나온다.
- 앞선 run 의 중간 결과를 다시 쓰지 않는다 (`state` 의 `cached` 는 아직 없다).
- 38번이 충돌용 메시에 바닥 패치와 벽 치마를 예산 밖에서 더하므로, 큰 타일은 `validate.budget_collision` 경고가 난다. `validation.budget` 이 `error` 면 실패한다.

## 시험

```
pytest tests/test_run_contract.py    # 가짜 스크립트 (tests/fake_scripts/)로 계약을 본다 (15초)
pytest tests/test_run_synth.py       # 합성 방 둘을 진짜 스크립트로 끝까지 돌린다 (1분 30초)
```
