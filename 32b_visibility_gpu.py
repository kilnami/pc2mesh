"""32_clean_normals.py의 '보이는 센서 찾기' (visible_viewpoints)를 GPU (torch CUDA)로 돌린다. 초안 (시험 전).

open3d가 없는 파이썬 (torch + numpy)으로 돌린다. 32번이 점·법선 축·가상 센서를 npz로 쓰고 이 스크립트를 부른다.
CPU판과 같은 식이다: 점에서 센서까지 선분 위 LOS_SAMPLES곳이 점유 격자의 채워진 칸에 닿으면 막힘 (점 자신의 면은 제외).
계산은 float64로 해서 CPU판과 같은 칸에 떨어지게 한다 (경계 점이 갈리지 않게).

실행: python 32b_visibility_gpu.py 들어올.npz 나갈.npz [--chunk 100000]
  들어올.npz: P (n,3) float64, N (n,3) 법선 (부호는 쓰지 않는다), V (m,3) 센서,
              OCC_CELL, OWN_SURFACE, LOS_CANDIDATES, LOS_SAMPLES (32번의 상수 그대로)
  나갈.npz:   index (n,) int64 = 점마다 고른 센서 번호, seen (n,) bool = 시선이 막히지 않은 센서를 찾았나
CUDA가 없으면 종료 코드 3 (부른 쪽이 CPU판으로 돌아간다).
"""
import argparse
import sys
import time

import numpy as np

EXIT_NO_CUDA = 3


def occupancy_grid(P, cell):  # 32번 occupancy_grid와 같다
    lo = P.min(axis=0) - 2 * cell
    idx = np.floor((P - lo) / cell).astype(int)
    grid = np.zeros(idx.max(axis=0) + 3, dtype=bool)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid, lo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--chunk", type=int, default=100_000, help="한 번에 처리할 점 수 (GPU 메모리는 chunk x 48 x 3 x 8 B의 몇 배)")
    args = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        print("CUDA를 쓸 수 없다", file=sys.stderr)
        sys.exit(EXIT_NO_CUDA)
    dev, f64 = "cuda", torch.float64

    z = np.load(args.src)
    P, N, V = z["P"], z["N"], z["V"]
    cell, own_dist = float(z["OCC_CELL"]), float(z["OWN_SURFACE"])
    n_cand, n_samples = int(z["LOS_CANDIDATES"]), int(z["LOS_SAMPLES"])
    t0 = time.time()

    grid_np, lo_np = occupancy_grid(P, cell)
    grid = torch.from_numpy(grid_np).to(dev)
    lo = torch.from_numpy(lo_np).to(dev)
    shape = torch.tensor(grid_np.shape, device=dev)
    t = torch.from_numpy(np.linspace(0, 1, n_samples + 2)[1:-1]).to(dev)  # CPU판과 같은 값
    Vg = torch.from_numpy(V).to(dev, f64)
    k = min(n_cand, len(V))

    def is_visible(p, n, v):
        Q = p[:, None] + t[None, :, None] * (v - p)[:, None]
        rel = Q - p[:, None]
        off = (rel * n[:, None]).sum(dim=2).abs()
        own = (off <= cell) & (rel.norm(dim=2) < own_dist)
        idx = torch.floor((Q - lo) / cell).long()
        inside = ((idx >= 0) & (idx < shape)).all(dim=2)
        idx = torch.minimum(idx.clamp(min=0), shape - 1)
        blocked = grid[idx[..., 0], idx[..., 1], idx[..., 2]] & inside & ~own
        return ~blocked.any(dim=1)

    out = np.empty(len(P), dtype=np.int64)
    seen = np.zeros(len(P), dtype=bool)
    for s in range(0, len(P), args.chunk):
        p = torch.from_numpy(P[s:s + args.chunk]).to(dev, f64)
        n = torch.from_numpy(N[s:s + args.chunk]).to(dev, f64)
        order = torch.topk(((p[:, None] - Vg[None]) ** 2).sum(dim=2), k, dim=1, largest=False).indices
        chosen = order[:, 0].clone()
        todo = torch.ones(len(p), dtype=torch.bool, device=dev)
        for j in range(order.shape[1]):  # 아직 못 정한 점만 다음 후보로 다시 검사
            if not todo.any():
                break
            ids_todo = torch.nonzero(todo).squeeze(1)
            cand = order[ids_todo, j]
            ok = is_visible(p[ids_todo], n[ids_todo], Vg[cand])
            ids = ids_todo[ok]
            chosen[ids] = cand[ok]
            todo[ids] = False
        out[s:s + args.chunk] = chosen.cpu().numpy()
        seen[s:s + args.chunk] = (~todo).cpu().numpy()
    np.savez(args.dst, index=out, seen=seen)
    print(f"  GPU 보이는 센서 찾기: 점 {len(P):,}개, 센서 {len(V)}개, {time.time() - t0:.1f}초")


if __name__ == "__main__":
    main()
