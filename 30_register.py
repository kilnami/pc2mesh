"""
3단계-0: 여러 시점의 스캔 합치기 (정합)

한 자리에서 찍은 스캔은 가구 뒤, 벽 모서리 같은 곳을 못 본다. 그 자리는 점이 없어서 Poisson이 막을 지어내거나
(34번이 점에서 먼 삼각형을 자르면) 구멍으로 남는다. 시점을 늘려 찍으면 그 자리가 채워진다.
이 단계는 시점마다 따로 나온 파일을 하나의 좌표계로 맞춰 합치고, 스캔 위치를 같이 저장한다.
스캔 위치가 있으면 32번이 법선 부호를 '각 점이 보이는 센서' 기준으로 정한다 (없으면 tangent 추정).

정합이 틀리면 벽이 이중으로 두꺼워져서 안 합치느니만 못하다. 그래서 두 가지를 잰다.
  1) 쌍마다 겹침(fitness: 5 cm 이내에 짝이 있는 점의 비율)과 오차(rmse). 기준에 못 미치면 합치지 않고 멈춘다 (--force 로 무시)
  2) 이중벽 검사: 여러 시점이 함께 본 큰 수직 벽 평면에서, 시점마다 벽의 위치(중앙값)가 얼마나 어긋나는지.
     정합 전(전역 정합 직후)과 후를 비교한다. 실제 눈에 보이는 문제(벽 두께)를 직접 재는 값이다

방법
  - 시점마다 바닥을 수평(z = 0)으로 맞춘다 (loaders.level_floor). 자세가 이미 정해진 다중 스캔 E57은 하나로 보고 한 번만 맞춘다
  - 바닥이 맞으면 어긋남은 yaw 하나와 x, y 이동뿐이라 전역 정합 결과를 그 4자유도로 줄인다
  - 전역 정합: FPFH 특징 + RANSAC 후보 몇 개와, 중심을 맞추고 yaw를 10°씩 돌려 ICP한 후보들 중 겹침(fitness)이 가장 큰 것
  - 정밀 정합: GICP (공 크기 30 → 10 → 5 cm)
  - 쌍마다 GICP 간선을 만들어 포즈 그래프로 한꺼번에 최적화한다 (시점이 셋 이상이면 고리가 닫혀서 오차가 퍼져 줄어든다)
  스캔 위치(센서)
  - 자세가 든 E57: 각 스캔의 위치를 자동으로 쓴다
  - 그 밖의 파일: 모른다. 스캐너 중심 좌표계로 내보낸 파일이면 --origin-is-sensor 로 파일 원점을 스캔 위치로 쓴다
    (원점이 우연히 점들 사이에 들어 있는지로는 구별할 수 없어서, 사용자가 알려 줘야 한다)
  - 하나라도 위치를 모르면 위치를 저장하지 않는다 (일부만 있으면 법선 부호가 오히려 틀린다)

입력: data/<이름>/raw/ 아래 점군 파일 전부 (이름순). 파일 하나가 시점 하나. 다중 스캔 E57 하나도 된다
출력: data/<이름>/merged.ply (정합해서 합친 점군. 바닥 z = 0), sensors_raw.npy (스캔 위치, merged 좌표계), source_id.npy (점마다 시점 번호),
      registration.json (변환, 쌍별 겹침·오차, 이중벽 검사)
다음 단계: python 31_prepare.py data/<이름>/merged.ply --name <이름> --sensors data/<이름>/sensors_raw.npy

실행:
  python 30_register.py office3f
  python 30_register.py office3f --force            # 기준에 못 미쳐도 합친다 (경고만 남김)
  python 30_register.py office3f --scale 0.001      # mm 데이터
  python 30_register.py office3f --origin-is-sensor # 파일마다 스캐너가 원점인 좌표계일 때
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from common import DATA_DIR
from loaders import level_floor, load_cloud, read_e57_with_sensors

reg = o3d.pipelines.registration

# ---- 바꿔볼 만한 파라미터 ----
COARSE_VOXEL = 0.10          # 전역 정합용 다운샘플 [m]
FINE_VOXEL = 0.03            # 정밀 정합용 다운샘플 [m]
KEEP_VOXEL = 0.005           # 합친 점군에 남기는 해상도 [m] (31번이 다시 줄인다. 메모리 때문에 원본 전부는 안 남긴다)
RANSAC_ITER = 200_000
RANSAC_TRIES = 3             # 전역 정합에서 RANSAC 을 되풀이하는 횟수 (후보를 늘린다)
ICP_STAGES = [0.30, 0.10, 0.05]   # GICP 공 크기 [m]. 큰 것부터 줄인다
ICP_ITER = 50
YAW_STEP = 10                # 전역 정합 fallback: yaw 후보 간격 [도]
FIT_MIN = 0.20               # 쌍의 fitness 기준: 작은 쪽 점군 중 5 cm 이내에 짝이 있는 비율 (겹침이 적은 쌍도 이만큼은 맞아야 한다)
RMSE_MAX = 0.025             # 5 cm 이내에 짝이 있는 점의 평균 제곱근 거리 기준 [m]
EDGE_FIT_MIN = 0.10          # 포즈 그래프에 넣는 고리 간선의 fitness 하한 (고리 닫기용이라 낮게)
WALL_BAND = 0.20             # 벽 검사: 벽 평면에서 이 안의 점을 벽 점으로 본다 [m]
WALL_MIN_POINTS = 300        # 벽 검사: 시점마다 이만큼의 벽 점이 있어야 비교한다
WALL_MAX_NZ = 0.3            # 벽 검사: 법선의 z 성분이 이 이하인 점(거의 수직 면)만 쓴다
WALL_MIN_PLANE = 1500        # 벽 검사: 평면 하나로 인정하는 수직 면 점 수 (3 cm 간격이면 약 1.4 m²)
WALL_TRIES = 8               # 벽 검사: 평면 찾기를 되풀이하는 최대 횟수
WALL_ANGLE = 8               # 벽 검사: 같은 벽으로 보는 법선 방향 차이 [도]
WALL_CELL = 0.25             # 벽 검사: 벽을 이 크기 격자로 나눠 칸마다 시점별 위치를 잰다 [m]
WALL_CELL_POINTS = 5         # 벽 검사: 칸에 시점의 점이 이만큼 있어야 쓴다
WALL_MIN_CELLS = 4           # 벽 검사: 두 시점이 함께 본 칸이 이만큼 있어야 비교한다
WALL_WARN = 0.02             # 벽 검사: 시점 사이 벽 위치 차이가 이 이상이면 경고 [m]
EXTS = {".e57", ".ply", ".pcd", ".xyz", ".txt", ".las", ".pts", ".xyzn", ".xyzrgb", ".bin"}


def rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def project_4dof(T):
    """회전을 z축 회전(yaw)만 남기고 z 이동은 0으로 한다 (두 점군 모두 바닥이 z = 0 이라서)."""
    out = rot_z(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
    out[:2, 3] = T[:2, 3]
    return out


def rel(poses, a, b):
    """a 의 좌표 -> b 의 좌표 변환 (둘 다 합친 좌표계로 가는 포즈에서)."""
    return np.linalg.inv(poses[b]) @ poses[a]


def load_unit(path, scale, up, origin_is_sensor):
    """파일 하나를 시점 하나로 읽는다. 바닥을 맞춘 점군, 그 변환, 센서 위치(맞춘 좌표계, 모르면 None) 등을 돌려준다."""
    sensors, mode = None, None
    if str(path).lower().endswith(".e57"):
        pcd, sensors = read_e57_with_sensors(str(path))
        if scale != 1.0:
            pcd.scale(scale, center=(0, 0, 0))
            sensors = None if sensors is None else sensors * scale
        mode = "e57 자세" if sensors is not None else None
    else:
        pcd = load_cloud(path, scale)
    if sensors is None and origin_is_sensor:
        sensors, mode = np.zeros((1, 3)), "파일 원점"
    n_raw = len(pcd.points)
    try:
        leveled, T, info = level_floor(pcd, up=up)
        tilt = info["tilt_deg"]
    except RuntimeError as e:
        print(f"  ※ 바닥을 못 찾아 맞추지 않음: {e}")
        leveled, T, tilt = pcd, np.eye(4), None
    if sensors is not None:
        sensors = sensors @ T[:3, :3].T + T[:3, 3]
    return {"file": Path(path).name, "pcd": leveled, "T_level": T, "sensors": sensors, "sensor_mode": mode,
            "leveled": tilt is not None, "tilt_deg": tilt, "points": n_raw}


def prep(pcd, voxel):
    p = pcd.voxel_down_sample(voxel)
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
    return p


def fpfh(p, voxel):
    return reg.compute_fpfh_feature(p, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5, max_nn=100))


def ransac_candidate(src, tgt, both_leveled, voxel=COARSE_VOXEL):
    """src -> tgt 변환 후보 하나: FPFH 특징 + RANSAC. 바닥이 맞은 쌍이면 yaw + x, y 이동으로 줄인다."""
    r = reg.registration_ransac_based_on_feature_matching(
        src, tgt, fpfh(src, voxel), fpfh(tgt, voxel), True, voxel * 1.5,
        reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(voxel * 1.5)],
        reg.RANSACConvergenceCriteria(RANSAC_ITER, 0.999))
    return project_4dof(r.transformation) if both_leveled else r.transformation


def yaw_sweep(src, tgt):
    """RANSAC이 실패했을 때: 중심을 맞추고 yaw를 돌려 가며 coarse ICP를 한 결과들."""
    cs, ct = np.asarray(src.points).mean(axis=0), np.asarray(tgt.points).mean(axis=0)
    out = []
    for yaw in range(0, 360, YAW_STEP):
        T = rot_z(yaw)
        T[:3, 3] = ct - T[:3, :3] @ cs
        T[2, 3] = 0.0
        out.append(reg.registration_icp(src, tgt, 0.5, T, reg.TransformationEstimationPointToPlane(),
                                        reg.ICPConvergenceCriteria(max_iteration=30)).transformation)
    return out


def best_of(cands, src, tgt, dist):
    scored = [(reg.evaluate_registration(src, tgt, dist, T), T) for T in cands]
    ev, T = max(scored, key=lambda x: x[0].fitness)
    return T, ev.fitness


def gicp(src, tgt, T):
    """정밀 정합. 공 크기를 줄여 가며 GICP. 마지막 공 크기에서의 변환을 돌려준다."""
    for p in (src, tgt):
        p.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(20))
    for d in ICP_STAGES:
        T = reg.registration_generalized_icp(src, tgt, d, T, reg.TransformationEstimationForGeneralizedICP(),
                                             reg.ICPConvergenceCriteria(max_iteration=ICP_ITER)).transformation
    return T


def stats(src, tgt, T, dist=0.05):
    ev = reg.evaluate_registration(src, tgt, dist, T)
    return float(ev.fitness), float(ev.inlier_rmse)


def dominant_wall(P, N):
    """수직 면 점들(P, 법선 N)에서 가장 큰 벽 평면 하나를 찾는다.
    1) 점 법선의 수평 방향(1° 칸)에서 가장 많이 모이는 방향을 고르고 (벽은 대개 서로 직각이라 방향이 몇 개로 모인다)
    2) 그 방향 점들을 법선 방향 위치(2 cm 칸)로 모아 가장 두꺼운 층을 벽으로 본다.
    법선 방향과 위치를 한꺼번에 모으면(허프 변환) 먼 점일수록 법선 오차가 위치 오차로 커져서 안 맞았다. RANSAC은 벽 점들이 이루는
    수평 슬랩을 평면으로 잡았다. (평면 위의 한 점, 수평 법선, 그 방향과 비슷한 점의 마스크)를 돌려준다."""
    th = np.arctan2(N[:, 1], N[:, 0]) % np.pi
    h, _ = np.histogram(th, bins=180, range=(0, np.pi))
    t0 = (np.argmax(np.convolve(np.r_[h[-2:], h, h[:2]], np.ones(5), "valid")) + 0.5) * np.pi / 180
    dth = np.abs((th - t0 + np.pi / 2) % np.pi - np.pi / 2)
    aligned = dth < np.radians(WALL_ANGLE)
    n0 = np.array([np.cos(t0), np.sin(t0), 0.0])
    rho = P @ n0
    hr, edges = np.histogram(rho[aligned], bins=max(int(np.ptp(rho[aligned]) / 0.02), 1) + 1)
    k = np.argmax(np.convolve(hr, np.ones(5), "valid")) + 2  # 10 cm 폭으로 모은 가장 두꺼운 층
    r0 = (edges[k] + edges[k + 1]) / 2
    Q = P[aligned & (np.abs(rho - r0) < WALL_BAND * 0.6)][:, :2]
    c = Q.mean(axis=0)
    u = np.linalg.svd(Q - c, full_matrices=False)[2][0]  # 벽의 방향 (수평)
    return np.array([c[0], c[1], 0.0]), np.array([-u[1], u[0], 0.0]), aligned


def wall_check(clouds, poses):
    """이중벽 검사. clouds[i] = 시점 i 의 점과 법선 (자기 좌표계), poses[i] = 시점 i -> 합친 좌표계.
    법선이 수평인 점(수직 면)만 모아 큰 벽 평면을 차례로 찾는다. 벽을 WALL_CELL 격자로 나눠 칸마다 시점별 벽 위치(평균)를 구하고,
    두 시점이 함께 본 칸에서만 위치 차이(칸별 차이의 중앙값)를 잰다. 시점마다 보이는 부분이 달라서 벽 전체의 중앙값끼리 빼면
    정합이 맞아도 어긋나 보였다. (가장 큰 차이 [m], 벽별 목록)을 돌려준다."""
    P, N, ids = [], [], []
    for i, (c, T) in enumerate(zip(clouds, poses)):
        p = np.asarray(c.points) @ T[:3, :3].T + T[:3, 3]
        n = np.asarray(c.normals) @ T[:3, :3].T
        keep = (np.abs(n[:, 2]) < WALL_MAX_NZ) & (p[:, 2] > 0.3) & (p[:, 2] < 2.0)
        P.append(p[keep])
        N.append(n[keep])
        ids.append(np.full(keep.sum(), i))
    P, N, ids = np.vstack(P), np.vstack(N), np.concatenate(ids)
    walls = []
    for _ in range(WALL_TRIES):
        if len(P) < WALL_MIN_PLANE:
            break
        c, n, aligned = dominant_wall(P, N)
        d = (P - c) @ n
        near = aligned & (np.abs(d) < WALL_BAND * 0.6)
        if near.sum() >= WALL_MIN_PLANE:
            along = (P - c) @ np.array([-n[1], n[0], 0.0])
            cell = (np.floor(along / WALL_CELL).astype(np.int64) * 1000 + np.floor(P[:, 2] / WALL_CELL).astype(np.int64))
            level = {}  # 시점 -> {칸: 벽 위치 평균}
            for i in range(len(poses)):
                m = near & (ids == i)
                if m.sum() < WALL_MIN_POINTS:
                    continue
                keys, inv = np.unique(cell[m], return_inverse=True)
                cnt = np.bincount(inv)
                mean = np.bincount(inv, weights=d[m]) / cnt
                level[i] = {int(k): float(v) for k, v, c_ in zip(keys, mean, cnt) if c_ >= WALL_CELL_POINTS}
            diffs = []
            for i in level:
                for j in level:
                    if i < j:
                        common = level[i].keys() & level[j].keys()
                        if len(common) >= WALL_MIN_CELLS:
                            diffs.append(abs(float(np.median([level[i][k] - level[j][k] for k in common]))))
            if diffs:
                walls.append({"points": int(near.sum()), "views": sorted(level), "offset_m": max(diffs),
                              "thickness_m": float(1.4826 * np.median(np.abs(d[near] - np.median(d[near]))))})
        rest = ~near
        P, N, ids = P[rest], N[rest], ids[rest]
    return max((w["offset_m"] for w in walls), default=None), walls


def register(units, coarse, fine, ref):
    """시점들을 기준 시점의 좌표계로 맞춘다. (전역 정합 직후 포즈, 최종 포즈)를 돌려준다. 포즈 = 시점 -> 합친 좌표계."""
    n = len(units)
    poses = [np.eye(4) for _ in units]
    print(f"\n[전역 정합] 기준 시점: {units[ref]['file']}")
    done, todo = [ref], [i for i in range(n) if i != ref]
    while todo:  # 이미 맞춘 시점들을 합친 것에 가장 잘 붙는 시점부터 붙인다
        target = o3d.geometry.PointCloud()
        for j in done:
            c = o3d.geometry.PointCloud(coarse[j])
            c.transform(poses[j])
            target += c
        best = None
        for i in todo:
            both = units[i]["leveled"] and all(units[j]["leveled"] for j in done)
            cands = [ransac_candidate(coarse[i], target, both) for _ in range(RANSAC_TRIES)]
            if both:  # RANSAC 은 반복되는 구조(줄지은 선반, 같은 모양의 방)에서 틀린 해에 붙기도 해서 yaw 후보를 항상 같이 본다
                cands += yaw_sweep(coarse[i], target)
            T, fit = best_of(cands, coarse[i], target, COARSE_VOXEL * 1.5)
            if best is None or fit > best[2]:
                best = (i, T, fit)
        i, T, fit = best
        poses[i] = T
        done.append(i)
        todo.remove(i)
        print(f"  {units[i]['file']}: 전역 정합 fitness {fit:.2f} (15 cm 이내 기준)")
    initial = [p.copy() for p in poses]

    print("\n[정밀 정합] GICP + 포즈 그래프")
    skeleton = set()
    for k in range(1, n):  # 맞춘 순서대로, 앞선 시점들 중 겹침이 가장 큰 것과 짝짓는다 (뼈대 간선. 반드시 넣는다)
        i = done[k]
        j = max(done[:k], key=lambda j: stats(fine[i], fine[j], rel(poses, i, j))[0])
        skeleton.add(tuple(sorted((i, j))))
    pg = reg.PoseGraph()
    for p in poses:
        pg.nodes.append(reg.PoseGraphNode(p))
    for a in range(n):
        for b in range(a + 1, n):
            if (a, b) not in skeleton and stats(fine[a], fine[b], rel(poses, a, b))[0] < EDGE_FIT_MIN:
                continue  # 겹침이 거의 없는 쌍은 고리 간선으로 쓰지 않는다
            T = gicp(fine[a], fine[b], rel(poses, a, b))  # a 의 좌표 -> b 의 좌표
            if (a, b) not in skeleton and stats(fine[a], fine[b], T)[0] < EDGE_FIT_MIN:
                continue
            info = reg.get_information_matrix_from_point_clouds(fine[a], fine[b], 0.05, T)
            pg.edges.append(reg.PoseGraphEdge(a, b, T, info, uncertain=(a, b) not in skeleton))
    reg.global_optimization(pg, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(),
                            reg.GlobalOptimizationOption(max_correspondence_distance=0.05, edge_prune_threshold=0.25,
                                                         preference_loop_closure=2.0, reference_node=ref))
    return initial, [np.array(node.pose) for node in pg.nodes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="data/ 아래 폴더 이름 (raw/ 에 시점별 점군 파일)")
    parser.add_argument("--files", nargs="+", help="합칠 파일 이름들 (raw/ 아래). 안 주면 raw/ 의 점군 파일 전부")
    parser.add_argument("--up", default="z", help="원본에서 위쪽 축: x, y, z, -x, -y, -z")
    parser.add_argument("--scale", type=float, default=1.0, help="단위 변환 배수 (mm 데이터면 0.001)")
    parser.add_argument("--origin-is-sensor", action="store_true",
                        help="E57 자세가 없는 파일은 파일 좌표계의 원점을 스캔 위치로 본다 (스캐너 중심 좌표계로 내보낸 파일일 때만. "
                             "잘라 낸 파일이나 현장 좌표계 파일은 틀린다)")
    parser.add_argument("--force", action="store_true", help="정합 기준에 못 미쳐도 멈추지 않고 합친다")
    args = parser.parse_args()
    o3d.utility.random.seed(0)  # RANSAC을 같은 입력에 같은 결과로

    folder = DATA_DIR / args.name
    raw = folder / "raw"
    files = [raw / Path(f).name for f in args.files] if args.files else sorted(p for p in raw.iterdir() if p.suffix.lower() in EXTS)
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        sys.exit(f"{raw} 에 없는 파일: {', '.join(missing)}")
    if not files:
        sys.exit(f"{raw} 에 점군 파일이 없다")
    t0 = time.time()
    print(f"[불러오기] 시점 {len(files)}개")
    units = []
    for f in files:
        u = load_unit(f, args.scale, args.up, args.origin_is_sensor)
        units.append(u)
        tilt = "보정 못 함" if u["tilt_deg"] is None else f"{u['tilt_deg']:.2f}°"
        print(f"  {u['file']}: 점 {u['points']:,}개, 기울기 {tilt}, 센서 위치: {u['sensor_mode'] or '모름'}")

    n = len(units)
    poses = [np.eye(4) for _ in units]
    edges, warnings, ok = [], [], True
    wall_before = wall_after = None
    coarse = [prep(u["pcd"], COARSE_VOXEL) for u in units]
    fine = [prep(u["pcd"], FINE_VOXEL) for u in units]

    if n > 1:
        ref = int(np.argmax([u["points"] for u in units]))
        initial, poses = register(units, coarse, fine, ref)

        print("\n[쌍별 결과] 5 cm 이내에 짝이 있는 점의 비율(점이 적은 쪽 기준), 평균 제곱근 거리")
        linked = set()
        for a in range(n):
            for b in range(a + 1, n):
                s, t = (a, b) if len(fine[a].points) <= len(fine[b].points) else (b, a)
                fit, rmse = stats(fine[s], fine[t], rel(poses, s, t))
                edges.append({"a": units[a]["file"], "b": units[b]["file"], "fitness": fit, "rmse": rmse})
                good = fit >= FIT_MIN and rmse <= RMSE_MAX
                note = "" if good else "  ← 기준 미달" if fit >= EDGE_FIT_MIN else "  (겹침 거의 없음)"
                print(f"  {units[a]['file']} ↔ {units[b]['file']}: fitness {fit:.2f}, rmse {rmse * 1000:.1f} mm{note}")
                if good:
                    linked |= {a, b}
                elif fit >= EDGE_FIT_MIN:
                    ok = False
        lost = [units[k]["file"] for k in range(n) if k not in linked]
        if lost:
            ok = False
            warnings.append(f"어느 시점과도 기준에 맞게 붙지 못함: {', '.join(lost)}")

        for tag, ps in (("전역 정합 직후", initial), ("정합 후", poses)):
            worst, walls = wall_check(fine, ps)
            if worst is None:
                print(f"\n[이중벽 검사 {tag}] 여러 시점이 함께 본 큰 수직 벽을 못 찾음 (겹치는 벽이 없거나 점이 모자람)")
                continue
            thick = " / ".join(f"{w['thickness_m'] * 1000:.0f}" for w in walls)
            print(f"\n[이중벽 검사 {tag}] 벽 {len(walls)}개, 시점 사이 벽 위치 차이 최대 {worst * 1000:.0f} mm, 두께(MAD) {thick} mm")
            if tag == "정합 후":
                wall_after = {"worst_offset_m": worst, "walls": walls}
                if worst > WALL_WARN:
                    ok = False
                    warnings.append(f"이중벽 의심: 시점 사이 벽 위치가 최대 {worst * 100:.1f} cm 어긋남 (기준 {WALL_WARN * 100:.0f} cm)")
            else:
                wall_before = {"worst_offset_m": worst, "walls": walls}
        for w in warnings:
            print(f"  ※ {w}")

    report = {"ok": ok, "warnings": warnings, "edges": edges, "wall_before": wall_before, "wall_after": wall_after,
              "units": [{"file": u["file"], "points": u["points"], "tilt_deg": u["tilt_deg"], "sensor_mode": u["sensor_mode"],
                         "pose": (poses[i] @ u["T_level"]).tolist()} for i, u in enumerate(units)],
              "thresholds": {"fitness_min": FIT_MIN, "rmse_max_m": RMSE_MAX, "wall_warn_m": WALL_WARN}}
    (folder / "registration.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if not ok and not args.force:
        sys.exit("\n정합이 기준에 못 미쳐 합치지 않았다 (registration.json 참고). 그래도 합치려면 --force")

    merged, source = o3d.geometry.PointCloud(), []
    for i, u in enumerate(units):  # 시점마다 KEEP_VOXEL 로 줄여 합친다
        p = u["pcd"].voxel_down_sample(KEEP_VOXEL)
        p.transform(poses[i])
        merged += p
        source.append(np.full(len(p.points), i, dtype=np.uint8))
    o3d.io.write_point_cloud(str(folder / "merged.ply"), merged)
    np.save(folder / "source_id.npy", np.concatenate(source))
    have = all(u["sensors"] is not None for u in units)
    if have:
        S = np.vstack([u["sensors"] @ poses[i][:3, :3].T + poses[i][:3, 3] for i, u in enumerate(units)])
        np.save(folder / "sensors_raw.npy", S)
    else:
        (folder / "sensors_raw.npy").unlink(missing_ok=True)
        print("\n※ 스캔 위치를 모르는 시점이 있어 sensors_raw.npy 를 만들지 않음 → 32번은 tangent 방식으로 법선 부호를 정한다")
    extra = f", sensors_raw.npy ({len(S)}개)" if have else ""
    print(f"\n저장: {folder}/merged.ply ({len(merged.points):,}점), registration.json{extra}  [{time.time() - t0:.0f} 초]")


if __name__ == "__main__":
    main()
