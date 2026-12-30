"""
물체에 비칠 환경맵(주변을 찍은 그림 6장, 큐브맵)을 스캔 점의 색으로 만든다. 43번 --reflection 이 쓴다.

방 가운데 한 점에서 사방을 보고, 방향마다 가장 가까운 점의 색을 칠한다. 스캔에 없는 방향은 아래 가정값으로 채운다.
  눈높이 근처의 빈 곳 = 창 (밝게), 위쪽 빈 곳 = 천장 (회백색), 아래쪽 빈 곳 = 보이는 바닥의 중간 색
거친 물체에는 흐린 그림이 비치도록 밉맵마다 더 흐리게 만들어 넣는다 (단계 k 는 거칠기 k / (단계 수 - 1)).

한계: 그림 한 장을 모든 물체가 같이 쓴다. 자리마다 다른 반사, 그늘, 움직이는 사람과 로봇은 나타나지 않는다.
시험: 2026-12-30 Gazebo Harmonic 에서 거울 공으로 방향을 확인했다. Fortress 에서는 안 해 봤다.
"""
import struct

import numpy as np

# ---- 바꿔볼 만한 파라미터 (밝기는 선형 값이고 실제 사무실과 맞춰 본 것이 아니라 화면을 보고 고른 가정값이다) ----
FACE_PX = 64                  # 가장 또렷한 단계의 면 한 변 [px]. 2의 거듭제곱
BRIGHTNESS = 0.4              # 전체 밝기 배율. 1 이면 의자가 하얗게 떴다 (사무실 스캔)
WINDOW = 5.0                  # 창으로 보는 빈 곳의 밝기 (배율 앞)
CEILING = 0.6                 # 천장으로 보는 빈 곳의 밝기 (배율 앞)
FLOOR_BELOW = -5.0            # 이 올려본각 아래의 빈 곳은 바닥 [deg]
CEILING_ABOVE = 35.0          # 이 올려본각 위의 빈 곳은 천장, 그 사이는 창 [deg]
GAP_NEIGHBORS = 4             # 이웃 8칸 가운데 이만큼 넘게 색이 있으면 빈 방향이 아니라 점 사이의 틈이다
VIEW_HEIGHT = 1.0             # 빈 공간 후보가 없을 때 보는 자리의 높이 [m]

GAMMA = 2.2                   # 점 색 (sRGB) → 선형 밝기
BLUR_SOURCE_PX = 32           # 흐린 단계를 셈할 때 쓰는 면 한 변 [px]
MIN_ALPHA = 0.02              # 흐림 폭 (거칠기 제곱)의 하한
DDS_HEADER_BYTES = 128
DXGI_RGBA16F = 113            # D3DFMT_A16B16G16R16F
LOOKUP = np.array([1.0, 1.0, -1.0])   # 그림을 찾는 방향 = 세계 방향의 z 를 뒤집은 것 (Ogre 는 왼손 좌표)


def face_directions(n):
    """면 6장의 픽셀마다 그림을 찾는 방향 (6, n, n, 3). 면 순서는 DDS 의 +X -X +Y -Y +Z -Z."""
    t = (np.arange(n) + 0.5) / n * 2 - 1
    u, v = np.meshgrid(t, t)
    one = np.ones_like(u)
    d = np.stack([np.stack(axes, axis=-1) for axes in (
        (one, -v, -u), (-one, -v, u), (u, one, v), (u, -one, -v), (u, -v, one), (-u, -v, -one))])
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def pixel_index(d, n):
    """찾는 방향 (m, 3) 이 놓이는 픽셀 번호 (면 * n * n + 행 * n + 열). face_directions 의 반대."""
    axis = np.abs(d).argmax(axis=1)
    major = np.take_along_axis(d, axis[:, None], axis=1)[:, 0]
    face = axis * 2 + (major < 0)
    x, y, z = (d / np.abs(major)[:, None]).T
    u = np.choose(face, [-z, z, x, x, x, -x])
    v = np.choose(face, [-y, -y, z, -z, -y, -y])
    col, row = (np.clip(((a + 1) / 2 * n).astype(int), 0, n - 1) for a in (u, v))
    return face * n * n + row * n + col


def view_point(P, free=None):
    """그림을 찍을 자리 [m]: 빈 공간 후보 (32번 virtual_sensors.npy) 가운데 그 중앙값에 가장 가까운 것. 없으면 점들의 가운데."""
    if free is not None and len(free):
        return free[np.argmin(np.linalg.norm(free - np.median(free, axis=0), axis=1))]
    return np.array([*np.median(P[:, :2], axis=0), P[:, 2].min() + VIEW_HEIGHT])


def fill_gaps(image):
    """점 사이의 틈 (가까운 벽은 점이 성겨 보인다)을 이웃 색의 평균으로 메운다. 안 메우면 벽에 창처럼 밝은 점이 생긴다."""
    padded = np.pad(image, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    n = image.shape[1]
    around = np.stack([padded[:, 1 + dy:1 + dy + n, 1 + dx:1 + dx + n] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    known = ~np.isnan(around[..., 0])
    gap = np.isnan(image[..., 0]) & (known.sum(axis=0) > GAP_NEIGHBORS)
    out = image.copy()
    out[gap] = np.nansum(around, axis=0)[gap] / known.sum(axis=0)[gap][:, None]
    return out


def look_around(P, C, center):
    """center 에서 본 가장 또렷한 단계 (6, FACE_PX, FACE_PX, 3) 와 빈 방향의 비율. P [m], C 는 0~1 sRGB."""
    rel = P - center
    r = np.linalg.norm(rel, axis=1)
    keep = r > 0
    rel, r, C = rel[keep], r[keep], C[keep]
    index = pixel_index(rel / r[:, None] * LOOKUP, FACE_PX)
    order = np.argsort(r, kind="stable")
    index, first = np.unique(index[order], return_index=True)   # 픽셀마다 가장 가까운 점
    image = np.full((6 * FACE_PX ** 2, 3), np.nan)
    image[index] = C[order[first]] ** GAMMA
    image = fill_gaps(image.reshape(6, FACE_PX, FACE_PX, 3)).reshape(-1, 3)

    world_z = (face_directions(FACE_PX) * LOOKUP).reshape(-1, 3)[:, 2]
    elevation = np.degrees(np.arcsin(world_z))
    empty = np.isnan(image[:, 0])
    below = elevation < FLOOR_BELOW
    seen = image[~empty & below] if (~empty & below).any() else image[~empty]
    image[empty & below] = np.median(seen, axis=0) if len(seen) else CEILING
    image[empty & ~below] = WINDOW
    image[empty & (elevation >= CEILING_ABOVE)] = CEILING
    return image.reshape(6, FACE_PX, FACE_PX, 3) * BRIGHTNESS, float(empty.mean())


def blur_levels(image):
    """밉맵 [(6, n, n, 3), ...] (n = FACE_PX, FACE_PX / 2, ..., 1). 뒤로 갈수록 거친 면에 비칠 흐린 그림 (GGX 무게로 섞는다)."""
    n = image.shape[1]
    k = n // BLUR_SOURCE_PX
    source = image.reshape(6, BLUR_SOURCE_PX, k, BLUR_SOURCE_PX, k, 3).mean(axis=(2, 4)).reshape(-1, 3)
    source_dir = face_directions(BLUR_SOURCE_PX).reshape(-1, 3)
    steps = int(np.log2(n))
    levels = [image]
    for step in range(1, steps + 1):
        px = n >> step
        alpha = max((step / steps) ** 2, MIN_ALPHA)
        cos = np.clip(face_directions(px).reshape(-1, 3) @ source_dir.T, 0, 1)
        weight = alpha ** 2 / ((1 + cos) / 2 * (alpha ** 2 - 1) + 1) ** 2 * cos
        levels.append((weight @ source / weight.sum(axis=1, keepdims=True)).reshape(6, px, px, 3))
    return levels


def dds_bytes(levels):
    """큐브맵 DDS (RGBA 반정밀도 실수, 밉맵 포함)."""
    n = levels[0].shape[1]
    flags, caps, caps2 = 0x2100F, 0x401008, 0xFE00   # 밉맵 있음 / 텍스처·밉맵·묶음 / 큐브맵과 면 6장
    header = (struct.pack("<4s7I44x", b"DDS ", 124, flags, n, n, n * 8, 0, len(levels))
              + struct.pack("<8I", 32, 4, DXGI_RGBA16F, 0, 0, 0, 0, 0) + struct.pack("<5I", caps, caps2, 0, 0, 0))
    assert len(header) == DDS_HEADER_BYTES
    body = [np.concatenate([level[face], np.ones(level.shape[1:3] + (1,))], axis=-1).astype("<f2").tobytes()
            for face in range(6) for level in levels]
    return header + b"".join(body)


def scan_env_map(P, C, free=None):
    """스캔 점 P (n, 3) [m], 색 C (n, 3) 0~1 로 (DDS 바이트, 본 자리 [m], 빈 방향 비율)을 만든다."""
    center = view_point(P, free)
    image, empty = look_around(P, C, center)
    return dds_bytes(blur_levels(image)), center, empty
