"""42번(점군 기하로 구조물·물체 나누기)의 대체: 이미지 모델 SAM 3 로 나눈다.

42번은 바닥 높이, 벽·지붕 평면 검출, DBSCAN 으로 나눈다. 여기서는 기하 규칙을 쓰지 않는다.
  1) 점군(normals.ply 의 색)을 방 안 여러 곳의 가상 카메라로 렌더링한다 (점 스플랫, z-버퍼). 화소마다 어느 점이 보이는지(점 번호)를 같이 남긴다.
  2) 렌더링한 그림마다 SAM 3 에 글 프롬프트(floor, wall, ceiling, desk, chair ...)를 주고 인스턴스 마스크를 받는다.
  3) 마스크 화소의 점 번호로 점에 되돌린다 (깊이 역투영 없이 점 번호를 바로 쓴다).
     구조물(floor/wall/ceiling)은 점마다 표를 센다. 물체는 그림마다 나온 인스턴스를 점이 겹치는 것끼리 합치고(같은 그림의 둘은 안 합친다),
     두 그림 이상에서 보인 것만 남긴다.
  4) 점마다 물체 표와 구조물 표를 견줘 라벨을 정한다. 출력은 42번과 같은 모양이라 43번·38번 --with-objects 가 그대로 읽는다.

출력: data/<이름>/objects.npz   labels: -1 바닥, -2 벽, -3 지붕, -4 작은 조각, 0 이상은 물체 번호 (큰 순서)
      data/<이름>/objects.json  물체 목록 (번호, 점 수, 범위, 종류, 종류 이름)
      data/<이름>/sam3/         시험 삼아 본 렌더링 그림과 마스크를 겹친 그림

실행 (torch·transformers·scipy 가 있는 파이썬으로):
  ~/venvs/sam3/bin/python 42_objects_sam3.py data/office3f --cam-spacing 2.0
  (open3d 는 쓰지 않는다. CUDA GPU 와 facebook/sam3 가중치 (HF 캐시)가 필요하다)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage, sparse

FLOOR, WALL, ROOF, SMALL = -1, -2, -3, -4        # 42번과 같은 표시
STRUCT = {"floor": FLOOR, "wall": WALL, "ceiling": ROOF}
STRUCT_PROMPTS = list(STRUCT)
OBJECT_PROMPTS = ["desk", "table", "chair", "sofa", "cabinet", "shelf", "bookcase", "monitor", "box",
                  "potted plant", "counter", "trash can"]
GROUP = {"desk": "table", "counter": "table", "shelf": "cabinet", "bookcase": "cabinet"}   # 같은 가구로 합칠 이름

W, H, FX = 1024, 768, 512.0       # 렌더링 크기, 초점 거리 (가로 시야 90°)
N_YAW = 4                         # 한 자리에서 보는 방향 수 (90° 시야로 한 바퀴)
CELL = 0.25                       # 카메라 자리를 찾는 격자 [m]
FLOOR_BAND = 0.05                 # 42번과 같다: 이 높이 아래 물체 점은 바닥 (43번이 발을 늘려 준다)
MIN_POINTS = 100                  # 42번과 같다: 점이 이보다 적은 덩어리는 작은 조각
MIN_SIZE = 0.15                   # 42번과 같다: 가장 긴 변이 이보다 짧으면 작은 조각 [m]
STAND_Z = 0.3                     # 42번과 같다
SCORE = 0.5                       # SAM 3 인스턴스 신뢰도 하한
MERGE_OVERLAP = 0.4               # 두 그림의 인스턴스를 합치는 기준: 겹친 점 / 작은 쪽 점 수
MERGE_MIN_POINTS = 50             # 합칠 때 겹친 점이 이 이상
COMPONENT_VOXEL = 0.05            # 물체 점에서 떨어진 잡점을 거르는 격자 [m]


def read_ply(path):
    """Open3D 가 쓴 binary_little_endian PLY 에서 점과 색을 읽는다 (이 파이썬에는 open3d 가 없다)."""
    types = {"double": "<f8", "float": "<f4", "float32": "<f4", "float64": "<f8", "uchar": "u1", "uint8": "u1"}
    with open(path, "rb") as f:
        props, n, fmt = [], 0, ""
        while True:
            line = f.readline().decode().strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element vertex"):
                n = int(line.split()[2])
            elif line.startswith("property"):
                _, t, name = line.split()
                props.append((name, types[t]))
            elif line == "end_header":
                break
        if fmt != "binary_little_endian":
            raise SystemExit(f"binary_little_endian PLY 만 읽는다: {fmt}")
        a = np.fromfile(f, dtype=np.dtype(props), count=n)
    P = np.stack([a["x"], a["y"], a["z"]], 1)
    if "red" not in a.dtype.names:
        raise SystemExit("색이 없는 점군이라 이미지 모델에 넣을 수 없다")
    return P, np.stack([a["red"], a["green"], a["blue"]], 1).astype(np.uint8)


def make_cameras(P, max_views, spacing, cam_h):
    """바닥이 보이고 카메라 높이 근처에 점이 없는(= 벽·가구 속이 아닌) 자리를 고르고, 서로 멀리 떨어지게 뽑는다."""
    lo = P[:, :2].min(0)
    ij = np.floor((P[:, :2] - lo) / CELL).astype(int)
    shape = ij.max(0) + 1
    floor = np.zeros(shape, bool)
    floor[tuple(ij[P[:, 2] < 0.15].T)] = True
    block = np.zeros(shape, bool)
    near = np.abs(P[:, 2] - cam_h) < 0.3
    block[tuple(ij[near].T)] = True
    block = ndimage.binary_dilation(block, iterations=2)           # 0.5 m 이내에 점이 있으면 안 된다
    cand = np.argwhere(floor & ~block)
    if not len(cand):
        raise SystemExit("카메라를 놓을 빈자리가 없다")
    xy = lo + (cand + 0.5) * CELL
    n_pos = max(1, max_views // N_YAW)
    chosen = [int(np.argmin(np.linalg.norm(xy - xy.mean(0), axis=1)))]
    d = np.linalg.norm(xy - xy[chosen[0]], axis=1)
    while len(chosen) < min(n_pos, len(xy)) and d.max() > spacing:    # 자리 사이가 spacing 이내가 될 때까지
        chosen.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(xy - xy[chosen[-1]], axis=1))
    cams = []
    for k in chosen:
        for a in np.arange(N_YAW) * 2 * np.pi / N_YAW + 0.3:
            C = np.array([xy[k, 0], xy[k, 1], cam_h])
            f = np.array([np.cos(a), np.sin(a), 0.0])
            right = np.cross(f, [0, 0, 1.0])
            down = np.cross(f, right)
            R = np.stack([right, down, f])
            cams.append((R, -R @ C))
    return cams


def render(Pg, Cg, R, t, spacing, device):
    """점을 z-버퍼로 그린다. (색 W x H x 3, 화소별 점 번호 H*W, 없으면 -1)"""
    cam = Pg @ R.T + t
    idx = (cam[:, 2] > 0.3).nonzero().squeeze(1)
    c = cam[idx]
    z = c[:, 2]
    order = torch.argsort(z)
    idx, c, z = idx[order], c[order], z[order]                       # 가까운 순서. 순서 번호가 곧 깊이 순위
    u = (FX * c[:, 0] / z + W / 2 - 0.5).round().long()
    v = (FX * c[:, 1] / z + H / 2 - 0.5).round().long()
    r = torch.clamp(torch.ceil(FX * spacing / z / 2), 0, 5).long()   # 점 하나가 덮는 반지름 [화소]
    best = torch.full((H * W,), 2**62, dtype=torch.long, device=device)
    rank = torch.arange(len(z), device=device)
    for rr in range(int(r.max().item()) + 1 if len(r) else 0):
        sel = r == rr
        if not sel.any():
            continue
        us, vs, ks = u[sel], v[sel], rank[sel]
        for dy in range(-rr, rr + 1):
            for dx in range(-rr, rr + 1):
                x, y = us + dx, vs + dy
                ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                best.scatter_reduce_(0, (y[ok] * W + x[ok]), ks[ok], "amin")
    has = best < 2**62
    idmap = torch.full((H * W,), -1, dtype=torch.long, device=device)
    idmap[has] = idx[best[has]]
    rgb = torch.full((H * W, 3), 255, dtype=torch.uint8, device=device)
    rgb[has] = Cg[idmap[has]]
    return rgb.view(H, W, 3), idmap


def encode_prompts(model, proc, prompts, device):
    """프롬프트마다 글 임베딩을 한 번만 만든다."""
    out = {}
    for p in prompts:
        ti = proc.tokenizer(p, return_tensors="pt", padding="max_length", max_length=32).to(device)
        with torch.no_grad():
            out[p] = (model.get_text_features(input_ids=ti["input_ids"], attention_mask=ti["attention_mask"]),
                      ti["attention_mask"])
    return out


def run_sam3(model, proc, img, texts, device):
    """프롬프트마다 SAM 3 를 돌려 (프롬프트, 신뢰도, bool 마스크) 목록을 돌려준다.
    그림 인코딩은 한 번만 하고 프롬프트마다 디코더만 돌린다 (프롬프트마다 전부 돌릴 때와 결과가 같고 7배 빠르다)."""
    inputs = proc(images=img, text="x", return_tensors="pt").to(device)
    out = []
    with torch.no_grad():
        vision = model.get_vision_features(pixel_values=inputs["pixel_values"].half())
        for prompt, (te, am) in texts.items():
            res = model(vision_embeds=vision, text_embeds=te, attention_mask=am)
            res = proc.post_process_instance_segmentation(res, threshold=SCORE, mask_threshold=0.5,
                                                          target_sizes=inputs["original_sizes"].tolist())[0]
            for m, sc in zip(res["masks"], res["scores"]):
                m = m.cpu().numpy().astype(bool)
                if m.sum() >= 200:
                    out.append((prompt, float(sc), m))
    return out


def merge_instances(items, n_points):
    """그림마다 나온 물체 인스턴스를 점이 겹치는 것끼리 합친다. 같은 그림의 둘은 한 묶음에 넣지 않는다."""
    M = len(items)
    rows = np.concatenate([np.full(len(it["pids"]), i) for i, it in enumerate(items)])
    cols = np.concatenate([it["pids"] for it in items])
    A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(M, n_points))
    inter = (A @ A.T).tocoo()
    size = np.array([len(it["pids"]) for it in items])
    pairs = []
    for i, j, n in zip(inter.row, inter.col, inter.data):
        if i < j and n >= MERGE_MIN_POINTS and items[i]["cls"] == items[j]["cls"] and items[i]["view"] != items[j]["view"]:
            ov = n / min(size[i], size[j])
            if ov >= MERGE_OVERLAP:
                pairs.append((ov, i, j))
    parent = list(range(M))
    views = [{it["view"]} for it in items]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for _, i, j in sorted(pairs, reverse=True):
        a, b = find(i), find(j)
        if a != b and not (views[a] & views[b]):
            parent[b] = a
            views[a] |= views[b]
    groups = {}
    for i in range(M):
        groups.setdefault(find(i), []).append(i)
    return A, list(groups.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="data/<이름> (normals.ply 가 있는 폴더)")
    ap.add_argument("--cam-spacing", type=float, default=2.0, help="카메라 자리 사이 거리 [m] (기본 2.0). 작을수록 그림이 많아진다")
    ap.add_argument("--max-views", type=int, default=400, help="그림 수 상한 (자리 수 x 4방향, 기본 400)")
    ap.add_argument("--cam-height", type=float, default=1.4, help="카메라 높이 [m]")
    ap.add_argument("--min-views", type=int, default=2, help="물체가 몇 장 이상의 그림에서 보여야 하나 (기본 2)")
    ap.add_argument("--min-coverage", type=float, default=0.3, help="점이 이 비율 이상 찍힌 그림만 쓴다 (방 밖을 보는 그림 제외, 기본 0.3)")
    ap.add_argument("--debug-views", type=int, default=8, help="그림과 마스크를 저장할 장 수")
    args = ap.parse_args()

    t0 = time.time()
    folder = Path(args.folder)
    spacing = json.loads((folder / "inspect.json").read_text())["voxel"]
    P, C = read_ply(folder / "normals.ply")
    print(f"[불러오기] 점 {len(P):,}개, 점 간격 {spacing * 100:g} cm")
    cams = make_cameras(P, args.max_views, args.cam_spacing, args.cam_height)
    print(f"[카메라] {len(cams)}개 (높이 {args.cam_height} m)")

    device = "cuda"
    from transformers import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.float16).to(device).eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    Pg = torch.from_numpy(P.astype(np.float32)).to(device)
    Cg = torch.from_numpy(C).to(device)
    prompts = STRUCT_PROMPTS + OBJECT_PROMPTS
    texts = encode_prompts(model, proc, prompts, device)
    dbg = folder / "sam3"
    dbg.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    palette = rng.integers(60, 255, (256, 3)).astype(np.uint8)

    struct_votes = torch.zeros((3, len(P)), dtype=torch.int16, device=device)
    items = []                                                       # 물체 인스턴스 (그림 하나에서 나온 것)
    for vi, (R, t) in enumerate(cams):
        rgb, idmap = render(Pg, Cg, torch.from_numpy(R.astype(np.float32)).to(device),
                            torch.from_numpy(t.astype(np.float32)).to(device), spacing, device)
        if (idmap >= 0).float().mean().item() < args.min_coverage:
            print(f"  그림 {vi + 1}/{len(cams)}: 점이 적게 보여서 건너뜀", flush=True)
            continue
        img = Image.fromarray(rgb.cpu().numpy())
        found = run_sam3(model, proc, img, texts, device)
        # 화소마다 가장 믿을 만한 인스턴스 하나. 구조물 마스크는 크고 가구 위로 번지기 쉬워서 물체가 이긴다
        inst = np.full((H, W), -1, np.int32)
        best = np.zeros((H, W), np.float32)
        for k, (prompt, s, m) in enumerate(found):
            score = s + (0 if prompt in STRUCT else 1)
            take = m & (score > best)
            inst[take] = k
            best[take] = score
        ids = idmap.cpu().numpy().reshape(H, W)
        for k, (prompt, s, m) in enumerate(found):
            pix = ids[(inst == k) & (ids >= 0)]
            if len(pix) < 50:
                continue
            pids = np.unique(pix)
            if prompt in STRUCT:
                kind = list(STRUCT).index(prompt)
                struct_votes[kind][torch.from_numpy(pids).to(device)] += 1
            else:
                items.append(dict(view=vi, cls=GROUP.get(prompt, prompt), pids=pids.astype(np.int64)))
        if vi < args.debug_views:
            over = np.asarray(img).copy()
            for k in np.unique(inst[inst >= 0]):
                over[inst == k] = (over[inst == k] * 0.4 + palette[k % 256] * 0.6).astype(np.uint8)
            img.save(dbg / f"view_{vi:02d}.png")
            Image.fromarray(over).save(dbg / f"view_{vi:02d}_sam3.png")
        print(f"  그림 {vi + 1}/{len(cams)}: 인스턴스 {len(found)}개 ({time.time() - t0:.0f}초)", flush=True)
    del model
    struct_votes = struct_votes.cpu().numpy()

    # 물체 인스턴스 합치기, 두 그림 이상에서 보인 것만 남기기
    labels = np.full(len(P), SMALL, np.int32)
    s_best = struct_votes.max(axis=0)
    s_kind = struct_votes.argmax(axis=0)
    labels[s_best >= 1] = np.array(list(STRUCT.values()))[s_kind[s_best >= 1]]
    objects = []
    min_views = min(args.min_views, max(1, len(cams) // 4))
    if items:
        A, groups = merge_instances(items, len(P))
        kept = []
        for g in groups:
            if len({items[i]["view"] for i in g}) >= min_views:
                kept.append(g)
        print(f"[합치기] 그림별 인스턴스 {len(items)}개 → 묶음 {len(groups)}개 → {min_views}장 이상에서 보인 것 {len(kept)}개")
        if kept:
            Gm = sparse.csr_matrix((np.ones(sum(len(g) for g in kept), np.float32),
                                    (np.concatenate([np.full(len(g), n) for n, g in enumerate(kept)]),
                                     np.concatenate(kept))), shape=(len(kept), len(items)))
            V = (Gm @ A).T.tocsr()                                   # 점 x 묶음: 그 묶음에 몇 번 표를 받았나
            o_best = np.asarray(V.argmax(axis=1)).ravel()
            o_votes = V.max(axis=1).toarray().ravel()
            take = (o_votes >= 2) & (o_votes >= s_best)               # 물체 표가 구조물 표 이상
            cls_of = [items[g[0]]["cls"] for g in kept]
            raw = np.where(take, o_best, -1)
            # 잡점 거르기: 묶음마다 5 cm 격자로 이어진 가장 큰 덩어리와 그 20% 이상 되는 덩어리만 남긴다
            final = []
            for n in range(len(kept)):
                pts = np.flatnonzero(raw == n)
                if len(pts) < MIN_POINTS:
                    continue
                q = np.floor(P[pts] / COMPONENT_VOXEL).astype(int)
                q -= q.min(0)
                grid = np.zeros(q.max(0) + 1, bool)
                grid[tuple(q.T)] = True
                comp, nc = ndimage.label(grid, structure=np.ones((3, 3, 3)))
                lab = comp[tuple(q.T)]
                cnt = np.bincount(lab, minlength=nc + 1)
                cnt[0] = 0
                good = np.flatnonzero(cnt >= max(0.2 * cnt.max(), 1))
                keep = pts[np.isin(lab, good)]
                lo, hi = P[keep].min(0), P[keep].max(0)
                if len(keep) < MIN_POINTS or (hi - lo).max() < MIN_SIZE:
                    continue
                final.append((len(keep), keep, cls_of[n], lo, hi))
            final.sort(key=lambda x: -x[0])
            for oid, (cnt, keep, cls, lo, hi) in enumerate(final):
                low = P[keep, 2] < FLOOR_BAND                         # 42번과 같게: 바닥 높이 아래 점은 바닥으로 뺀다
                labels[keep[~low]] = oid
                labels[keep[low]] = FLOOR
                objects.append(dict(id=oid, points=int((~low).sum()), min=lo.round(3).tolist(), max=hi.round(3).tolist(),
                                    kind="standing" if lo[2] <= STAND_Z else "hanging", **{"class": cls}))
    np.savez_compressed(folder / "objects.npz", labels=labels)
    (folder / "objects.json").write_text(json.dumps(dict(gap=None, source="sam3", prompts=prompts, objects=objects),
                                                    indent=1, ensure_ascii=False))
    n = len(labels)
    print(f"[저장] 바닥 {np.mean(labels == FLOOR):.1%}  벽 {np.mean(labels == WALL):.1%}  지붕 {np.mean(labels == ROOF):.1%}  "
          f"물체 {np.mean(labels >= 0):.1%} ({n:,}점 중)  작은 조각 {np.mean(labels == SMALL):.1%}")
    print(f"[물체] {len(objects)}개: " + ", ".join(f"{o['class']}({o['points']})" for o in objects[:20]))
    print(f"  ({time.time() - t0:.0f}초) → {folder}/objects.npz, objects.json")


if __name__ == "__main__":
    main()
