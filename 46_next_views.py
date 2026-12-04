"""
시점 추천: 어디서 한 번 더 찍으면 구멍이 가장 많이 메워지는가

한 자리에서 찍은 스캔은 가구 뒤나 모서리를 못 본다. 그 자리는 점이 없어서 Poisson이 면을 지어내고 34번이 그것을 잘라 구멍이 된다.
이 스크립트는 그 '지어낸 면'을 아직 못 본 곳의 표본으로 삼아, 새로 스캐너를 세울 위치를 추천한다.
  1) Poisson(raw)을 만들어, 입력 점에서 TRIM_X x voxel 넘게 떨어진 삼각형(34번이 자르는 것)을 모은다.
     너무 먼 것(HOLE_MAX 초과)과 장면 밖은 뺀다. 넓이에 비례해 표본점을 뽑는다
  2) 기존 스캐너(sensors.npy)에서 그 표본점이 보이는지 광선으로 잰다. 안 보이는 것 = 가려서 못 본 곳(가림 구멍).
     보이는데도 비어 있는 것은 먼 거리, 유리 같은 '반환이 없는 곳'이라 시점을 옮겨도 안 메워질 수 있어 따로 센다.
     스캐너 위치를 모르면(sensors.npy 없음) 전부 가림 구멍으로 본다
  3) 바닥 위 후보 지점(격자)에서 가림 구멍 표본이 보이는 넓이를 잰다. 보인다 = 거리가 RANGE 이내, 표본 면이 후보를 향함(법선 각도),
     그리고 정리한 메시에 가리지 않음
  4) 욕심쟁이로 고른다: 가장 많이 보이는 지점을 고르고, 그 지점에서 보이는 표본은 덮인 것으로 빼고 다시 고른다.
     기존 스캐너와 이미 고른 지점에서 MIN_SEP 이상 떨어진 곳만 후보로 쓴다 (가까운 시점은 같은 곳을 본다)

한계 (읽을 때 꼭 알아 둘 것)
  - '지어낸 면'은 실제로 표면이 있는 곳과 그냥 빈 공간이 섞여 있다. 추천 위치는 '못 본 곳을 볼 수 있는 자리'이지 거기에 표면이 있다는 보장이 아니다
  - 후보 지점은 바닥 점이 있는 곳에서 장비 높이(--height)로 잡는다. 실제로 그 자리에 설 수 있는지(가구, 문)는 모른다.
    메시에서 CLEAR 이내에 벽이나 물체가 있는 곳은 뺀다
  - 좌표는 31번 이후 좌표계(미터, z가 위, 바닥 z = 0, 장면 중심이 원점)다. 그림(next_views.png)에서 위치를 찾아가라

입력: data/<이름>/normals.ply, inspect.json (31, 32번 결과), sensors.npy (있으면)
출력: data/<이름>/next_views.json, next_views.png

실행:
  python 46_next_views.py office3f                 # 3곳 추천
  python 46_next_views.py office3f --k 5 --height 1.4
  python 46_next_views.py office --probe 3.0,-2.0  # 이 위치에서 찍으면 얼마나 메워지나 (추천과 별개로 잼)
"""
import argparse
import importlib
import json
import time

import numpy as np
import open3d as o3d

from common import DATA_DIR

m33 = importlib.import_module("33_reconstruct_eval")  # 파일 이름이 숫자로 시작해서 import 문 대신 씀
m34 = importlib.import_module("34_export")

# ---- 바꿔볼 만한 파라미터 ----
HOLE_MAX = 1.0         # 지어낸 면 중 입력 점에서 이 이내인 것만 구멍으로 본다 [m] (더 먼 곳은 방 밖을 닫으려고 만든 면)
N_SAMPLES = 15_000     # 구멍 표본점 수
RANGE = 10.0           # 스캐너가 볼 수 있는 거리 [m]
COS_MIN = 0.2          # 표본 면의 법선과 시선이 이루는 각의 cos 하한 (이보다 비스듬하면 못 본 것으로 침)
EPS = 0.08             # 광선이 표본점 앞 이만큼 안에서 막힌 것은 같은 표면으로 보고 가림으로 치지 않는다 [m]
CELL = 0.5             # 후보 지점 격자 간격 [m] (후보가 MAX_CANDIDATES 를 넘으면 키운다)
MAX_CANDIDATES = 1500
FLOOR_BAND = 0.1       # 이 높이 아래 점을 바닥으로 본다 [m]
FLOOR_MIN_POINTS = 3   # 격자 칸에 바닥 점이 이만큼 있으면 후보
CLEAR = 0.4            # 후보 둘레 이 거리 안에 메시가 있으면 뺀다 [m]
MIN_SEP = 1.5          # 기존 스캐너·이미 고른 지점에서 이만큼 떨어진 곳만 [m]
MIN_GAIN = 0.01        # 가림 구멍 넓이의 이 비율보다 덜 메우면 거기서 멈춘다
CHUNK = 2_000_000      # 광선을 한 번에 쏘는 수


def poisson_meshes(pcd, depth):
    """Poisson(raw)과 밀도로 자른 것 (33번 reconstruct 와 같은 방법. BPA는 필요 없어서 따로 만든다)."""
    raw, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    trim = o3d.geometry.TriangleMesh(raw)
    trim.remove_vertices_by_mask(np.asarray(density) < np.quantile(np.asarray(density), m33.DENSITY_QUANTILE))
    return raw, trim


def hole_samples(raw, pcd, voxel, n, seed=0):
    """Poisson raw 에서 입력 점과 멀리 떨어진(=지어낸) 삼각형 위에서 넓이에 비례해 뽑은 표본점, 법선, 표본 하나가 나타내는 넓이."""
    V, T = np.asarray(raw.vertices), np.asarray(raw.triangles)
    P = np.asarray(pcd.points)
    cen = V[T].mean(axis=1)
    d = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cen)).compute_point_cloud_distance(pcd))
    lo, hi = P.min(axis=0) - 0.3, P.max(axis=0) + 0.3
    sel = (d > m34.TRIM_X * voxel) & (d < HOLE_MAX) & np.all((cen >= lo) & (cen <= hi), axis=1) & (cen[:, 2] > -0.05)
    idx = np.flatnonzero(sel)
    cross = np.cross(V[T[idx, 1]] - V[T[idx, 0]], V[T[idx, 2]] - V[T[idx, 0]])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    if len(idx) == 0 or area.sum() == 0:
        raise SystemExit("구멍(지어낸 면)이 없다: 점에서 멀리 떨어진 삼각형을 못 찾음")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(idx), n, p=area / area.sum())
    t = idx[pick]
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    Q = V[T[t, 0]] + u[:, None] * (V[T[t, 1]] - V[T[t, 0]]) + v[:, None] * (V[T[t, 2]] - V[T[t, 0]])
    N = cross[pick] / np.maximum(np.linalg.norm(cross[pick], axis=1, keepdims=True), 1e-12)
    return Q, N, area.sum() / n, int(sel.sum())


def make_scene(mesh):
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return sc


def cast(scene, origins, dirs):
    """광선 (N x 3 원점, N x 3 방향)의 맞은 거리 (안 맞으면 inf)."""
    out = np.empty(len(origins), dtype=np.float32)
    for s in range(0, len(origins), CHUNK):
        rays = np.c_[origins[s:s + CHUNK], dirs[s:s + CHUNK]].astype(np.float32)
        out[s:s + CHUNK] = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return out


def visible(scene, c, Q, N):
    """위치 c 에서 표본 Q(법선 N)가 보이는가 (거리, 법선 각도, 안 가려짐). 불리언 배열."""
    vec = Q - c
    dist = np.linalg.norm(vec, axis=1)
    dirs = vec / np.maximum(dist[:, None], 1e-9)
    ok = (dist < RANGE) & (np.abs(np.einsum("ij,ij->i", N, dirs)) > COS_MIN)
    idx = np.flatnonzero(ok)
    if len(idx):
        t = cast(scene, np.tile(c, (len(idx), 1)), dirs[idx])
        ok[idx] = t >= dist[idx] - EPS
    return ok


def candidates(P, scene, height, cell):
    """바닥 점이 있는 격자 칸의 중심에서 장비 높이에 선 지점. 둘레(수평 8방향)에 CLEAR 이내 메시가 있거나 발밑이 바닥이 아니면 뺀다."""
    floor = P[P[:, 2] < FLOOR_BAND]
    lo = P[:, :2].min(axis=0)
    ij = np.floor((floor[:, :2] - lo) / cell).astype(int)
    keys, cnt = np.unique(ij, axis=0, return_counts=True)
    xy = lo + (keys[cnt >= FLOOR_MIN_POINTS] + 0.5) * cell
    pos = np.c_[xy, np.full(len(xy), height)]
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang), np.zeros(8)], axis=1)
    near = np.zeros(len(pos), dtype=bool)
    for r in ring:
        near |= cast(scene, pos, np.tile(r, (len(pos), 1))) < CLEAR
    down = cast(scene, pos, np.tile([0.0, 0.0, -1.0], (len(pos), 1)))
    return pos[~near & (down < height + 0.25)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="data/ 아래 폴더 이름 (32번까지 마친 것)")
    parser.add_argument("--k", type=int, default=3, help="추천할 위치 수")
    parser.add_argument("--height", type=float, help="스캐너 높이 [m] (기본: 기존 스캐너 높이의 중앙값, 없으면 1.4)")
    parser.add_argument("--probe", action="append", help="x,y 위치에서 찍으면 가림 구멍을 얼마나 메우는지만 잼 (여러 번 줄 수 있음)")
    parser.add_argument("--no-png", action="store_true", help="그림을 만들지 않음")
    args = parser.parse_args()

    folder = DATA_DIR / args.name
    info = json.loads((folder / "inspect.json").read_text())
    voxel, depth = info["voxel"], info["recommended"]["poisson_depth"]
    pcd = o3d.io.read_point_cloud(str(folder / "normals.ply"))
    P = np.asarray(pcd.points)
    sensors = np.load(folder / "sensors.npy") if (folder / "sensors.npy").exists() else None
    height = args.height or (float(np.median(sensors[:, 2])) if sensors is not None else 1.4)
    t0 = time.time()

    print(f"[재구성] 점 {len(P):,}개, Poisson depth {depth}")
    raw, trim = poisson_meshes(pcd, depth)
    mesh, _ = m34.clean(trim, P, voxel)
    scene = make_scene(mesh)
    Q, N, per, n_tri = hole_samples(raw, pcd, voxel, N_SAMPLES)
    print(f"[구멍 표본] 지어낸 삼각형 {n_tri:,}개 → 표본 {len(Q):,}점 (표본 하나 {per * 1e4:.1f} cm², 합 {per * len(Q):.1f} m²)")

    seen = np.zeros(len(Q), dtype=bool)
    if sensors is not None:
        for s in sensors:
            seen |= visible(scene, s, Q, N)
    shadow = ~seen
    print(f"  기존 스캐너 {0 if sensors is None else len(sensors)}개에서 보임(반환이 없는 구멍) {seen.mean():.0%}, "
          f"안 보임(가림 구멍) {shadow.mean():.0%} = {per * shadow.sum():.1f} m²")
    if shadow.sum() == 0:
        raise SystemExit("가림 구멍이 없다 (구멍이 전부 기존 스캐너에서 보이는 곳이라 시점을 옮겨도 안 메워질 것이다)")

    if args.probe:
        for p in args.probe:
            x, y = (float(v) for v in p.split(","))
            c = np.array([x, y, height])
            v = visible(scene, c, Q, N)
            print(f"[probe] ({x:.2f}, {y:.2f}, {height:.2f}) 에서 가림 구멍 {per * (v & shadow).sum():.1f} m² "
                  f"({(v & shadow).sum() / shadow.sum():.1%}) 가 보임")
        return

    area = np.ptp(P[:, :2], axis=0).prod()
    cell = max(CELL, float(np.sqrt(area / MAX_CANDIDATES)))
    cand = candidates(P, scene, height, cell)
    print(f"[후보] 격자 {cell:.2f} m, 스캐너 높이 {height:.2f} m → 후보 {len(cand)}곳")
    V = np.zeros((len(cand), int(shadow.sum())), dtype=bool)
    for i, c in enumerate(cand):
        V[i] = visible(scene, c, Q[shadow], N[shadow])
    w = per
    covered = np.zeros(V.shape[1], dtype=bool)
    taken = [] if sensors is None else [s[:2] for s in sensors]
    picks, total = [], per * V.shape[1]
    for _ in range(args.k):
        gain = (V & ~covered).sum(axis=1) * w
        for t in taken:  # 기존 스캐너, 이미 고른 곳과 가까운 후보는 제외
            gain[np.linalg.norm(cand[:, :2] - t, axis=1) < MIN_SEP] = -1
        best = int(np.argmax(gain))
        if gain[best] < MIN_GAIN * total:
            break
        covered |= V[best]
        taken.append(cand[best, :2])
        picks.append({"x": float(cand[best, 0]), "y": float(cand[best, 1]), "z": float(height), "gain_m2": float(gain[best]),
                      "gain_frac": float(gain[best] / total), "cumulative_frac": float(covered.sum() * w / total)})

    print(f"\n[추천] 가림 구멍 {total:.1f} m² 중 (좌표: 31번 이후 좌표계, 미터)")
    for i, p in enumerate(picks, 1):
        d = "" if sensors is None else f", 가장 가까운 기존 스캐너까지 {np.linalg.norm(sensors[:, :2] - [p['x'], p['y']], axis=1).min():.1f} m"
        print(f"  {i}. ({p['x']:+.2f}, {p['y']:+.2f}) 에서 {p['gain_m2']:.1f} m² ({p['gain_frac']:.0%}) 새로 보임, 누적 {p['cumulative_frac']:.0%}{d}")
    if not picks:
        print("  기준(MIN_GAIN)을 넘는 후보가 없다")
    out = {"height": height, "shadow_area_m2": float(total), "visible_but_empty_frac": float(seen.mean()),
           "existing_sensors": None if sensors is None else sensors.tolist(), "picks": picks}
    (folder / "next_views.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    if not args.no_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        have = {f.name for f in font_manager.fontManager.ttflist}
        plt.rcParams["font.family"] = next((f for f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "AppleGothic")
                                            if f in have), "DejaVu Sans")  # 한글 글꼴이 없으면 제목 글자가 깨진다
        fig, ax = plt.subplots(figsize=(9, 9))
        sub = P[::max(len(P) // 300_000, 1)]
        ax.scatter(sub[:, 0], sub[:, 1], s=0.2, c="#bbbbbb", linewidths=0)
        ax.scatter(Q[seen, 0], Q[seen, 1], s=3, c="#e6a500", label="구멍(기존 스캐너에서 보임)")
        ax.scatter(Q[shadow, 0], Q[shadow, 1], s=3, c="#d62728", label="가림 구멍(기존 스캐너에서 안 보임)")
        if sensors is not None:
            ax.scatter(sensors[:, 0], sensors[:, 1], marker="^", s=120, c="#1f77b4", edgecolors="k", label="기존 스캐너", zorder=5)
        for i, p in enumerate(picks, 1):
            ax.scatter(p["x"], p["y"], marker="*", s=420, c="#2ca02c", edgecolors="k", zorder=6)
            ax.annotate(f"{i} ({p['gain_frac']:.0%})", (p["x"], p["y"]), xytext=(8, 8), textcoords="offset points", fontsize=13, weight="bold")
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"{args.name}: 추천 시점 (별, 괄호 = 새로 메우는 가림 구멍 비율)")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(folder / "next_views.png", dpi=90)
        print(f"그림: {folder}/next_views.png")
    print(f"\n저장: {folder}/next_views.json  [{time.time() - t0:.0f} 초]")


if __name__ == "__main__":
    main()
