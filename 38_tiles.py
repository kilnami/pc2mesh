"""
5단계-1: 넓은 현장을 타일로 나눠 내보내기 (메시 분할 1·2단계)

34번은 장면 전체를 메시 하나로 만든다. 현장이 넓어지면 메시와 텍스처가 면적에 비례해 커진다
(공장 190 m²에서 이미 삼각형 100만 개, 텍스처 4096²). 그래서 바닥을 격자 타일로 나눠 타일마다
보기용 메시 + 텍스처 + 충돌용 메시를 따로 만든다. 현장이 넓어져도 타일 하나의 크기는 예산 안에 머문다.
  예산 (타일 하나): 보기용 삼각형 VISUAL_MAX 이하, 텍스처 JPEG 8192² 이하 (보통 4096²), 충돌용 삼각형 COLLISION_MAX 이하
         (월드 하나: 보기용 삼각형 합 3,000만 이하)

  1) 나누기: normals.ply(32번 결과)의 점을 바닥 (x, y) 격자 타일로 나눈다. 칸 수는 --grid 로 정하거나
     --tile-size 로 칸 크기를 준다. 타일마다 경계 바깥 OVERLAP 만큼의 점을 더 가져와 재구성한다.
     (Poisson은 점이 끊기는 가장자리에서 면이 부정확하다. 그 가장자리가 타일 밖에 떨어지게 한다)
     층 나누기(1F, 2F)는 아직 없다: 한 층짜리 현장만 된다 (LEVEL)
  2) 타일마다 34번과 같은 과정: Poisson 재구성 → 정리 (34번의 clean)
     Poisson depth는 점 묶음이 작아지면 같이 줄여서 칸 크기를 voxel 근처로 유지한다 (poisson_trim 참고)
  3) 줄이기와 자르기: 순서가 중요하다.
     경계 바깥까지 포함한 메시를 먼저 줄이고, 그다음 타일 경계에서 자른다.
     자른 뒤에 줄이면 줄이기가 경계 꼭짓점을 움직여서 이웃 타일과 틈이 생긴다.
     자르기: 경계선(축에 평행한 평면)에 걸친 삼각형을 평면에서 잘라 새 꼭짓점을 만든다 (색은 섞어서 이음).
     두 타일이 같은 선에서 자르므로 겹치지도 비지도 않는다.
     삼각형 수는 34번처럼 표에서 고른다 (벗어난 거리 95%, 바닥 구멍. 표는 자른 메시로 잰다). 예산이 상한이다.
  4) 텍스처: 타일마다 34번의 칸 나누기로 굽고 JPEG (품질 JPEG_QUALITY)로 저장한다. 메시는 OBJ 그대로.
     --texture-color scan 이면 꼭짓점 색 대신 원본 점의 색을 픽셀마다 칠한다 (31번 --color-cloud 가 저장한 것). 색이 꼭짓점 수에
     매이지 않아서 삼각형은 SCAN_VISUAL_MIN 까지 줄인다 (모양이 34번의 VISUAL_TOL 을 못 맞추면 더 많은 것을 고른다)
     파일 이름은 texture_<타일>.jpg: 모델마다 같은 이름(texture.jpg)이면 Gazebo가 텍스처를 섞어 쓴다 (TEXTURE_FILE 참고)
  5) 내보내기: models/<타일>/ 폴더 (visual.obj + visual.mtl + texture_<타일>.jpg (+ 같은 내용의 texture.jpg), collision.obj, model.config, model.sdf),
     model.sdf 에는 충돌 메시만 둔다. 바닥 받침 상자(floor_support: 스캔이 바닥을 못 본 구멍에서 빠지지 않게)는
     --floor-support 를 줄 때만 넣는다. 기본은 뺀다: 플랫폼(메시 올리기)이 받침 아랫면(윗면 - 두께 0.1 m)을 건물 바닥으로
     읽어 월드를 0.1 m 올렸고, 그 월드에서 Go2 가 걷지 못했다 (받침을 빼니 바닥 z = 0 으로 읽고 걸었다). 구멍은 올리는 쪽이 바닥 평면으로 메운다
     world.sdf (타일 전부 include + 월드 플러그인), tiles.json (타일 경계)
     충돌 OBJ에는 꼭짓점 법선(vn)을 넣는다. 없으면 Gazebo 물리가 기동 중에 죽는 환경이 있다.
  6) 이음매 확인: 이웃한 두 타일의 경계선 위 점이 상대 타일 메시에서 얼마나 떨어져 있는지 잰다.
  7) 물체 빼기 (--with-objects): 42번이 나누고 43번이 모델로 만든 물체의 점을 타일 재구성에서 뺀다. 타일은 구조물만 담고,
     물체는 43번 모델 폴더를 models/ 에 복사해 world.sdf 에서 <pose> 와 함께 include 한다 (objects.json 에 목록).
     바닥 패치와 벽 치마는 물체 점까지 넣은 전체 점으로 찾는다. 물체를 뺀 자리는 점이 없지만 점으로 둘러싸인 '못 본 바닥'이라서
     패치가 덮는다 (패치 높이는 주변 메시 바닥을 따른다). 점이 모자라 모델이 안 된 덩어리는 빼지 않고 타일에 남는다.

입력: data/<이름>/normals.ply, inspect.json (31, 32번 결과). --with-objects 면 objects.npz (42번)와 objects/ (43번)도
출력: data/<이름>/tiles/ (world.sdf, tiles.json, models/ (+ 물체 모델, objects.json)), data/<이름>/tiles_report.json

실행:
  python 38_tiles.py factory --grid 2x2 --gt data/factory/gt/prepared.ply
  python 38_tiles.py factory --grid 6x9 --only f1_struct_x2y3   # 한 타일만 (시험용)
  python 38_tiles.py factory --grid 2x2 --tile-workers 4        # 타일 4개를 동시에 (build_parallel 참고)
"""
import argparse
import contextlib
import ctypes
import importlib
import io
import json
import multiprocessing as mp
import multiprocessing.connection
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import open3d as o3d

from common import DATA_DIR, load_color_cloud

m33 = importlib.import_module("33_reconstruct_eval")  # 파일 이름이 숫자로 시작해서 import 문 대신 씀
m34 = importlib.import_module("34_export")

# ---- 바꿔볼 만한 파라미터 ----
TILE_SIZE = 15.0           # --grid 가 없을 때 타일 한 변의 목표 [m] (공장 밀도에서 예산에 맞는 크기)
OVERLAP = 1.0              # 타일 바깥으로 이만큼 더 가져와 재구성 [m]
EDGE_PAD = 0.05            # 점이 있는 범위보다 이만큼 더 넓게 타일 바깥 경계를 잡는다 [m]
VISUAL_MAX = 1_000_000     # 예산: 타일 하나의 보기용 삼각형
FILL_SCAN_MIN = 220_000    # --fill-visual 과 --texture-color scan 을 같이 쓸 때 SCAN_VISUAL_MIN 대신 쓰는 값. 바닥 패치 (사무실 타일에서 최대 3만 개)를
                           # 더해도 512 x 512 = 262,144 칸 안에 들어, 삼각형 하나의 텍스처 칸이 8 px 로 남는다 (넘으면 4 px 로 줄어 색이 뭉개진다)
FILL_VISUAL_MAX = 450_000  # --fill-visual 일 때 고를 보기용 삼각형 상한. 뒷면까지 두 배가 되고 바닥 패치가 더해져도 VISUAL_MAX 안에 들게 한다
VISUAL_DENSITY = 4400      # 보기용 최소 밀도 [삼각형/m²]: 예산 100만 개 ÷ (공장 밀도에서 알맞은 타일 15 x 15 m).
                           # 색은 꼭짓점에 실려 있어서 34번의 '10만 개 이상'(4 m² 책상 장면 기준)은 넓은 타일에서 색을 뭉갠다.
                           # 면적당으로 정하면 타일 크기와 상관없이 밀도가 일정하다
SCAN_VISUAL_MIN = 250_000  # --texture-color scan 일 때 보기용 최소 삼각형. 색을 위해 많이 둘 까닭이 없다. 텍스처 4096 px 에서
                           # 삼각형 칸이 8 px 이 되는 상한 (512² = 262,144) 보다 조금 적게 (벽 치마 몫). 넘으면 칸이 4 px 로 줄어 색이 거칠다
COLLISION_MAX = 100_000    # 예산: 타일 하나의 충돌용 삼각형
TEXTURE_PX = 4096          # 텍스처 한 변 목표 [px] (예산 상한 8192)
JPEG_QUALITY = 90
TEXTURE_COPY = "texture.jpg"          # 규격상의 이름. 같은 내용의 사본으로만 둔다 (visual.mtl 은 가리키지 않아 Gazebo 는 안 읽는다)
TEXTURE_FILE = "texture_{tile}.jpg"   # 텍스처 파일 이름. 타일마다 달라야 한다: 이름이 같으면(texture.jpg) Gazebo(ogre2)가
                                      # 모델이 달라도 같은 이름의 텍스처 하나를 모든 타일에 쓴다 (벽에 엉뚱한 색 얼룩, 확인함)
LEVEL, PREFIX = "1F", "f1_struct"   # tiles.json 의 level, 모델 폴더 이름 앞부분 (<PREFIX>_x0y0)
SEAM_OK = 0.01             # 이음매: 경계 점이 상대 타일 메시에서 이 이내면 맞닿은 것 [m]
SEAM_GAP = 0.05            # 이보다 멀면 건너편에 면이 없는 것 (구멍)이라 따로 센다 [m]
WORLD = "{name}_world"
PARALLEL_POISSON_THREADS = 1   # 타일을 동시에 만들 때 타일마다의 Poisson 스레드 수. 여럿이면 open3d 0.20이 가끔 죽는다 (43번 POISSON_THREADS)
PR_SET_PDEATHSIG = 1           # 리눅스 prctl: 부모가 죽으면 이 프로세스에 신호를 보내라

MODEL_CONFIG = m34.MODEL_CONFIG.replace("scene.sdf", "model.sdf").replace("34_export.py", "38_tiles.py")
FLOOR_BAND = 0.15          # 바닥 높이를 재는 점의 높이 상한 [m]
FLOOR_PCT = 5              # 받침 윗면 = 타일 바닥 점 높이의 이 백분위 (스캔한 바닥 밑에 숨도록 낮게)
SUPPORT_THICK = 0.1        # 바닥 받침 상자 두께 [m]. 받침은 --floor-support 를 줄 때만 넣는다 (아래 SUPPORT 와 docstring 5 참고)
SUPPORT = """      <!-- 바닥 받침: 스캔에 바닥이 없는 자리(물체에 가려 못 본 곳)에서 로봇이 빠지지 않게 하는 보이지 않는 얇은 상자.
           윗면이 스캔한 바닥보다 약간 낮아서, 바닥이 있는 곳은 충돌 메시가 그대로 받친다 -->
      <collision name="floor_support">
        <pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>
        <geometry><box><size>{sx:.3f} {sy:.3f} {sz:g}</size></box></geometry>
      </collision>
"""
MODEL_SDF_SUPPORT = m34.SDF.replace("    </link>", SUPPORT + "    </link>")

PLUGINS = """    <!-- 월드 플러그인 (Gazebo Fortress 이름). Garden 이상이면 gz-sim-<이름>-system / gz::sim::systems::<이름> -->
    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
"""

# Gazebo Garden 이후(Harmonic 포함)는 플러그인 이름이 gz-sim-<이름>-system / gz::sim::systems::<이름> 이다
PLUGINS_HARMONIC = (PLUGINS.replace("ignition-gazebo-", "gz-sim-").replace("ignition::gazebo::systems::", "gz::sim::systems::")
                    .replace("(Gazebo Fortress 이름). Garden 이상이면 gz-sim-<이름>-system / gz::sim::systems::<이름>", "(Gazebo Harmonic 이름)"))

WORLD_SDF = """<?xml version="1.0"?>
<!-- 타일로 나눈 월드. 타일 모델은 models/ 폴더에 있다 (README.txt 의 실행 방법 참고) -->
<sdf version="1.9">
  <world name="{world}">
{plugins}    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <gravity>0 0 -9.81</gravity>
    <scene>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.75 0.85 0.95 1</background>
    </scene>
    <light type="directional" name="sun">
      <pose>0 0 10 0 0 0</pose>
      <direction>-0.5 0.1 -0.9</direction>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <cast_shadows>true</cast_shadows>
    </light>
{includes}  </world>
</sdf>
"""

README = """{name} 타일 월드 (점군 → 메시 변환, 타일 {n}개)

구성
  world.sdf        월드 (플러그인 + 조명 + 타일 전부 include)
  tiles.json       타일 경계 (world_tiles/v1)
  models/<타일>/    타일 모델: visual.obj + visual.mtl + texture_<타일>.jpg (+ texture.jpg 사본), collision.obj, model.config, model.sdf
  좌표: 미터, z축 위, 바닥 z = 0. 타일 메시는 월드 좌표 그대로라서 include 에 pose 가 없다.

실행 (압축을 푼 폴더에서)
  Gazebo Fortress (ROS 2 Humble):   IGN_GAZEBO_RESOURCE_PATH=$PWD/models ign gazebo world.sdf
  Gazebo Garden 이상:               GZ_SIM_RESOURCE_PATH=$PWD/models gz sim world.sdf  (world.sdf 의 플러그인 이름도 바꿔야 함)

참고
  - 타일 경계에서 삼각형을 잘라 맞췄다. 두 타일은 따로 재구성했기 때문에 경계에서 표면이 수 mm 어긋날 수 있다.
  - 충돌 OBJ 에는 꼭짓점 법선(vn)이 들어 있다.
{support}  - 텍스처 파일 이름이 타일마다 다르다 (texture_<타일>.jpg). 모델마다 texture.jpg 로 같으면 Gazebo 가 한 텍스처를 모든 타일에 쓴다.
    visual.mtl 은 texture_<타일>.jpg 를 가리킨다. 같은 내용의 texture.jpg 사본을 폴더마다 함께 두었다 (플랫폼이 이 이름을 찾을 때용).
  - 층 나누기는 아직 없다 (level 은 전부 {level}).
{objects}"""

README_OBJECTS = """  - 물체 {n}개는 타일이 아니라 models/<물체>/ 모델로 따로 들어 있고 world.sdf 가 <pose> 와 함께 include 한다 (목록: objects.json).
    물체 모델의 원점은 물체 바닥 중심이고 메시는 그 원점 기준 좌표다. 타일에는 물체 점이 빠져 있다. 모델은 static 이다.
"""


README_SUPPORT = """  - model.sdf 에 바닥 받침(floor_support, 보이지 않는 얇은 상자)이 있다. 스캔이 바닥을 못 본 구멍(물체에 가려진 곳)에서 로봇이 빠지지 않게 한다.
    윗면은 스캔한 바닥보다 약간 낮다. 바닥이 평평한 현장용이다 (구덩이나 경사가 있으면 받침을 빼야 한다).
    받침 아랫면을 건물 바닥으로 읽는 도구는 월드를 받침 두께만큼 올린다. 그런 곳에 올릴 패키지에는 쓰지 않는다.
"""
README_NO_SUPPORT = """  - 바닥 받침(floor_support)은 없다. 스캔이 바닥을 못 본 구멍(물체에 가려진 곳)에는 충돌 바닥이 없어 로봇이 빠질 수 있다.
    올리는 도구가 바닥 평면을 넣어 주면 괜찮다. 바닥이 평평한 현장에서 Gazebo 로 바로 쓰려면 --floor-support 로 다시 내보낸다.
"""


def make_tiles(P, tile_size, grid):
    """점이 있는 바닥 범위를 같은 크기 타일로 나눈다. 경계는 cm 단위로 반올림."""
    lo, hi = P[:, :2].min(axis=0) - EDGE_PAD, P[:, :2].max(axis=0) + EDGE_PAD
    n = np.array(grid) if grid else np.ceil((hi - lo) / tile_size).astype(int)
    xs, ys = (np.round(np.linspace(lo[a], hi[a], n[a] + 1), 2) for a in (0, 1))
    return [dict(name=f"{PREFIX}_x{i}y{j}", ix=i, iy=j, bounds=[xs[i], ys[j], xs[i + 1], ys[j + 1]])
            for j in range(n[1]) for i in range(n[0])]


def in_bounds(P, b, margin=0.0):
    return ((P[:, 0] >= b[0] - margin) & (P[:, 0] <= b[2] + margin) &
            (P[:, 1] >= b[1] - margin) & (P[:, 1] <= b[3] + margin))


def floor_level(P):
    """타일 안 점의 바닥 높이: FLOOR_BAND 아래 점 높이의 FLOOR_PCT 백분위 (mm 단위로 반올림). 바닥 점이 없으면 0"""
    z = P[P[:, 2] < FLOOR_BAND, 2]
    return round(float(np.percentile(z, FLOOR_PCT)), 3) if len(z) else 0.0


def poisson_trim(pcd, voxel, depth=None, quantile=None, n_threads=-1):
    """Poisson 재구성 + 밀도 trim (33번과 같은 방법). depth는 이 점 묶음에서 칸 크기(= 묶음 크기 x 1.1 / 2^depth)가
    voxel에 가장 가깝게 정한다. 31번은 '칸이 voxel 이하'가 되게 올려 잡지만, 작은 점 묶음(타일)에서 voxel보다 촘촘한
    칸을 쓰면 점이 닿지 않는 칸에서 꼭짓점 색이 어두워졌다 (공장 타일 하나에서 색 밝기 중앙값: 점 0.366,
    칸 1.1 cm → 0.303, 칸 2.1 cm → 0.380).
    n_threads: Poisson 스레드 수 (-1이면 CPU 수). 여럿이면 결과가 실행마다 조금씩 다르고, 작은 점 묶음 (43번 물체)에서는
    open3d 0.20이 가끔 죽는다. 타일은 스레드 하나면 약 3배 느려서 (15 m 칸 19초 → 61초) 기본값은 그대로 둔다."""
    extent = pcd.get_axis_aligned_bounding_box().get_extent().max()
    depth = depth or int(np.round(np.log2(extent * 1.1 / voxel)))
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth, n_threads=n_threads)
    density = np.asarray(density)
    quantile = m33.DENSITY_QUANTILE if quantile is None else quantile
    mesh.remove_vertices_by_mask(density < np.quantile(density, quantile))
    return mesh, depth, extent * 1.1 / 2 ** depth


def clip_plane(V, C, T, axis, c, keep_above):
    """축 axis의 값이 c 이상(keep_above) 또는 이하인 쪽만 남긴다.
    평면에 걸친 삼각형은 평면에서 잘라 새 꼭짓점을 만든다 (모서리 위에서 선형으로, 색도 같은 비율로 섞음).
    같은 모서리를 쓰는 이웃 삼각형은 새 꼭짓점을 함께 쓴다."""
    nv = len(V)
    d = (V[:, axis] - c) * (1 if keep_above else -1)        # d >= 0 이면 남는 쪽
    inside = (d >= 0)[T]                                    # (삼각형, 3)
    n_in = inside.sum(axis=1)
    whole = T[n_in == 3]
    mixed = np.flatnonzero((n_in == 1) | (n_in == 2))
    if len(mixed) == 0:
        return V, C, whole
    Tm, im = T[mixed], inside[mixed]
    k = np.argmax(im == (n_in[mixed] == 1)[:, None], axis=1)  # 혼자 다른 꼭짓점 (1개만 안이면 그 점, 2개가 안이면 밖의 점)
    r = np.arange(len(mixed))
    a, b, c2 = Tm[r, k], Tm[r, (k + 1) % 3], Tm[r, (k + 2) % 3]  # 돌려도 감는 방향은 그대로
    eu, ev = np.concatenate([a, a]), np.concatenate([b, c2])    # 평면과 만나는 모서리 (a-b, a-c2)
    key = np.minimum(eu, ev) * nv + np.maximum(eu, ev)
    uniq, inv = np.unique(key, return_inverse=True)
    lo, hi = uniq // nv, uniq % nv
    t = (d[lo] / (d[lo] - d[hi]))[:, None]
    newV = V[lo] + t * (V[hi] - V[lo])
    newV[:, axis] = c                                       # 경계선 위에 정확히 놓는다
    newC = C[lo] + t * (C[hi] - C[lo])
    p_ab, p_ac = nv + inv[:len(mixed)], nv + inv[len(mixed):]
    one = n_in[mixed] == 1                                  # 안쪽 꼭짓점이 a 하나: 삼각형 하나가 남는다
    two = ~one                                              # 안쪽이 b, c2 둘: 사각형 (p_ab, b, c2, p_ac) → 삼각형 둘
    tris = [whole,
            np.c_[a[one], p_ab[one], p_ac[one]],
            np.c_[p_ab[two], b[two], c2[two]],
            np.c_[p_ab[two], c2[two], p_ac[two]]]
    return np.vstack([V, newV]), np.vstack([C, newC]), np.vstack(tris)


def clip_mesh(mesh, bounds):
    """메시를 [x0, y0, x1, y1] 안으로 자른다 (z는 그대로)."""
    V, C = np.asarray(mesh.vertices), np.asarray(mesh.vertex_colors)
    T = np.asarray(mesh.triangles).astype(np.int64)
    x0, y0, x1, y1 = bounds
    for axis, c, above in [(0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)]:
        V, C, T = clip_plane(V, C, T, axis, c, above)
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T.astype(np.int32)))
    out.vertex_colors = o3d.utility.Vector3dVector(np.clip(C, 0, 1))
    out.remove_unreferenced_vertices()
    out.remove_degenerate_triangles()
    out.remove_unreferenced_vertices()
    out.compute_vertex_normals()
    return out


def tile_floor_patch(collision, P, bounds):
    """타일 충돌 메시에 바닥 패치를 합친다 (34번의 floor_patch). (합친 메시, 패치 삼각형 수, 정보)를 돌려준다.
    점은 타일 밖까지 전부 넘긴다: 물체 밑이 타일 경계에 걸쳐 있어도 범위 안인지(점으로 둘러싸였는지) 알아야 한다.
    경계에 걸친 칸은 메시가 경계에서 잘려 있어 구멍으로 잡히므로, 패치는 경계에서 잘라 쓴다. 이웃 타일도 같은 선에서 자르므로 겹치지도 비지도 않는다."""
    patch, info = m34.floor_patch(collision, P, bounds)
    if patch is None:
        return collision, 0, info
    patch.vertex_colors = o3d.utility.Vector3dVector(np.zeros((len(patch.vertices), 3)))   # clip_mesh 가 색도 같이 자른다
    patch = clip_mesh(patch, bounds)
    patch.vertex_colors = o3d.utility.Vector3dVector(np.zeros((0, 3)))
    merged = o3d.geometry.TriangleMesh(collision)
    merged += patch
    return merged, len(patch.triangles), info


def tile_visual_floor(visual, P, bounds):
    """타일 보기용 메시에 바닥 패치를 합친다 (34번의 visual_floor_patch). (합친 메시, 패치 삼각형 수, 정보)를 돌려준다. 경계에서 자르는 까닭은 tile_floor_patch 와 같다."""
    patch, info = m34.visual_floor_patch(visual, P, bounds)
    if patch is None:
        return visual, 0, info
    patch = clip_mesh(patch, bounds)
    merged = o3d.geometry.TriangleMesh(visual)
    merged += patch
    return merged, len(patch.triangles), info


def tile_wall_skirt(collision, visual, walls, bounds):
    """타일의 충돌용·보기용 메시에 벽 치마를 합친다 (34번의 wall_skirt). (충돌용, 보기용, 치마 삼각형 수, 정보)를 돌려준다.
    치마는 이 타일의 충돌 메시에서 구해서, 타일 경계에서 자른다 (이웃 타일도 같은 선에서 자른다). 보기용에는 벽 색을 입힌다."""
    skirt, info = m34.wall_skirt(collision, walls)
    if skirt is None:
        return collision, visual, 0, info
    colored = m34.color_skirt(o3d.geometry.TriangleMesh(skirt), visual)        # 자르기 전에 (꼭짓점 4개씩 묶음이 필요하다)
    skirt.vertex_colors = o3d.utility.Vector3dVector(np.zeros((len(skirt.vertices), 3)))
    sk_col, sk_vis = clip_mesh(skirt, bounds), clip_mesh(colored, bounds)
    sk_col.vertex_colors = o3d.utility.Vector3dVector(np.zeros((0, 3)))
    collision = o3d.geometry.TriangleMesh(collision)
    collision += sk_col
    visual = o3d.geometry.TriangleMesh(visual)
    visual += sk_vis
    return collision, visual, len(sk_col.triangles), info


def make_table(mesh_ext, bounds, P_floor, extra=(), aside=()):
    """34번의 줄이기 표를 타일 단위로: [(자른 메시, 벗어난 거리 95% [m], 바닥 구멍, 표의 삼각형 수)]. 앞 행에서 이어서 줄인다.
    줄이기는 경계 바깥을 포함한 메시에, 표의 값은 경계에서 자른 메시로 센다.
    aside 도 더 넣을 삼각형 수인데 다음 행은 이 메시에서 잇지 않는다 (넣어도 다른 행이 그대로다. 충돌용이 바뀌지 않게).
    extra 는 표에 더 넣을 삼각형 수 (타일 몫). 표의 삼각형 수는 줄 이름이다. 자른 뒤 실제 개수는 그보다 조금 적을 수 있다 (예산 상한은 실제 개수로 본다)."""
    base = clip_mesh(mesh_ext, bounds)
    samples = np.asarray(base.sample_points_uniformly(m34.N_SAMPLES).points)
    rows = [(base, 0.0, m34.floor_hole_ratio(base, P_floor), len(base.triangles))]
    cur, cur_clip = mesh_ext, base
    print(f"  {'정리 후':>9} ({len(base.triangles):>9,}) | 0.0 mm | 바닥 구멍 {rows[0][2]:.1%}")
    ladder = sorted({n for n in m34.TABLE_TRIANGLES if n <= VISUAL_MAX} | set(extra) | set(aside), reverse=True)
    for n in [n for n in ladder if n < len(base.triangles)]:
        target = int(n * len(cur.triangles) / len(cur_clip.triangles))   # 바깥 몫까지 합친 목표
        for _ in range(3):  # 자른 뒤 n을 넘으면 목표를 낮춰 다시 (예산 상한)
            nxt = m34.decimate(cur, target)
            nxt_clip = clip_mesh(nxt, bounds)
            if len(nxt_clip.triangles) <= n:
                break
            target = int(target * n / len(nxt_clip.triangles) * 0.97)
        if n not in aside:
            cur, cur_clip = nxt, nxt_clip
        mean, p95 = m34.deviation(samples, nxt_clip)
        holes = m34.floor_hole_ratio(nxt_clip, P_floor)
        rows.append((nxt_clip, p95, holes, n))
        print(f"  {n:>9,} ({len(nxt_clip.triangles):>9,}) | {mean * 1000:5.1f} / {p95 * 1000:5.1f} mm | 바닥 구멍 {holes:.1%}")
    return rows


def pick(rows, tol, min_triangles, cap):
    """벗어난 거리 95%가 tol 이하, 바닥 구멍이 안 늘고, 표의 삼각형 수가 min_triangles 이상, 실제 개수가 cap 이하인
    가장 작은 메시. 없으면 cap 이하 중 가장 큰 메시 (기준을 못 맞췄다고 알린다)."""
    hole0, n0 = rows[0][2], rows[0][3]
    ok = [m for m, p95, h, n in rows
          if p95 <= tol and h <= hole0 + m34.HOLE_TOL and min(min_triangles, n0) <= n and len(m.triangles) <= cap]
    if ok:
        return min(ok, key=lambda m: len(m.triangles)), True
    return max((m for m, *_ in rows if len(m.triangles) <= cap), key=lambda m: len(m.triangles)), False


def model_sdf(tile, floor_z=None):
    """타일 모델 SDF: 충돌 메시. floor_z 를 주면 타일 크기의 바닥 받침 상자(윗면 z = floor_z)도 넣는다."""
    if floor_z is None:
        return m34.SDF.format(name=tile["name"])
    x0, y0, x1, y1 = tile["bounds"]
    return MODEL_SDF_SUPPORT.format(name=tile["name"], cx=(x0 + x1) / 2, cy=(y0 + y1) / 2,
                                    cz=floor_z - SUPPORT_THICK / 2, sx=x1 - x0, sy=y1 - y0, sz=SUPPORT_THICK)


def write_tile(folder, tile, visual, collision, floor_z=None, config=MODEL_CONFIG, scan=None, at=None, back_faces=False):
    """models/<타일>/ 에 파일을 쓰고 (텍스처 한 변 px, 파일 크기 MB 딕셔너리)를 돌려준다. floor_z 는 바닥 받침 윗면 높이 (None 이면 받침 없음).
    물체 모델(43번)도 이 함수로 쓴다 (tile = {name, bounds}, config = 그 파일 이름을 적은 model.config 양식).
    scan, at 은 34번 bake_texture 로 간다 (원본 점 색). back_faces 면 보기용에 뒤집은 면을 한 벌 더 넣는다 (34번 add_back_faces)."""
    folder.mkdir(parents=True, exist_ok=True)
    textured, cell, size = m34.bake_texture(visual, scan, at)
    if back_faces:
        textured = m34.add_back_faces(textured)
    collision = o3d.geometry.TriangleMesh(collision)
    collision.vertex_colors = o3d.utility.Vector3dVector(np.zeros((0, 3)))  # 충돌용은 색이 필요 없다
    for m in (textured, collision):
        m.triangle_normals = o3d.utility.Vector3dVector(np.zeros((0, 3)))   # obj는 꼭짓점 법선만 담는다
    o3d.io.write_triangle_mesh(str(folder / "visual.obj"), textured, write_vertex_colors=False)  # 색은 텍스처에 있다
    texture = TEXTURE_FILE.format(tile=tile["name"])
    o3d.io.write_image(str(folder / texture), textured.textures[0], quality=JPEG_QUALITY)
    shutil.copyfile(folder / texture, folder / TEXTURE_COPY)   # 플랫폼 규격의 texture.jpg (mtl 은 위의 고유 이름을 가리킨다)
    (folder / "visual_0.png").unlink(missing_ok=True)      # Open3D가 같이 쓴 (뒤집힌) png는 안 쓴다
    mtl = folder / "visual.mtl"
    mtl.write_text(mtl.read_text().replace("visual_0.png", texture))
    o3d.io.write_triangle_mesh(str(folder / "collision.obj"), collision)   # 꼭짓점 법선(vn) 포함
    (folder / "model.config").write_text(config.format(name=tile["name"]))
    (folder / "model.sdf").write_text(model_sdf(tile, floor_z))
    sizes = {f.name: f.stat().st_size / 2 ** 20 for f in folder.iterdir()}
    return size, sizes


def line_points(mesh, axis, c, lo, hi):
    """타일 경계선(축 axis의 값 = c)에 놓인 꼭짓점과 그 모서리의 중점 (경계선 위 구간 [lo, hi]만)."""
    V, T = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    on = np.abs(V[:, axis] - c) < 1e-6
    E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    E = np.unique(E[on[E[:, 0]] & on[E[:, 1]]], axis=0)
    pts = np.vstack([V[on], (V[E[:, 0]] + V[E[:, 1]]) / 2])
    along = pts[:, 1 - axis]
    return pts[(along >= lo) & (along <= hi)]


def seam_report(tiles, meshes):
    """이웃한 타일 쌍마다, 한쪽 경계선 위 점이 상대 타일 메시에서 떨어진 거리. 양쪽 방향을 합친다.
    SEAM_GAP 넘게 먼 점은 상대 쪽에 면이 없는 곳(구멍)이라 이음매 어긋남에서 빼고 따로 센다."""
    by = {(t["ix"], t["iy"]): t for t in tiles if t["name"] in meshes}
    rows = []
    for (ix, iy), a in by.items():
        for (nx, ny, axis) in [(ix + 1, iy, 0), (ix, iy + 1, 1)]:
            b = by.get((nx, ny))
            if b is None:
                continue
            c = a["bounds"][2 + axis]                       # a 의 위쪽(x1 또는 y1) 경계 = b 의 아래쪽 경계
            lo = max(a["bounds"][1 - axis], b["bounds"][1 - axis])
            hi = min(a["bounds"][3 - axis], b["bounds"][3 - axis])
            for kind in ("visual", "collision"):
                ma, mb = meshes[a["name"]][kind], meshes[b["name"]][kind]
                d = np.concatenate([_dist(line_points(m1, axis, c, lo, hi), m2) for m1, m2 in [(ma, mb), (mb, ma)]])
                near = d[d <= SEAM_GAP]
                rows.append(dict(pair=f"{a['name']} | {b['name']}", kind=kind, points=len(d),
                                 touch=float(np.mean(d <= SEAM_OK)), hole=float(np.mean(d > SEAM_GAP)),
                                 median_mm=float(np.median(near) * 1000) if len(near) else None,
                                 p95_mm=float(np.percentile(near, 95) * 1000) if len(near) else None))
    return rows


def _dist(points, mesh):
    if len(points) == 0:
        return np.zeros(0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene.compute_distance(o3d.core.Tensor(points, dtype=o3d.core.float32)).numpy()


MESH_PARTS = dict(vertices=o3d.utility.Vector3dVector, triangles=o3d.utility.Vector3iVector, vertex_normals=o3d.utility.Vector3dVector,
                  triangle_normals=o3d.utility.Vector3dVector, vertex_colors=o3d.utility.Vector3dVector)


def _pack(mesh):
    """메시를 프로세스 사이로 보낼 수 있는 배열로 푼다 (open3d 메시는 직렬화가 안 된다)."""
    return {part: np.asarray(getattr(mesh, part)) for part in MESH_PARTS}


def _unpack(parts):
    mesh = o3d.geometry.TriangleMesh()
    for part, vector in MESH_PARTS.items():
        setattr(mesh, part, vector(parts[part]))
    return mesh


def _tile_worker(conn, build, tile, parent):
    """일꾼 프로세스: 타일 하나를 만들어 (출력, 오류, 보고 항목, 보기용, 충돌용)을 보낸다. 출력은 모아 보내 다른 타일과 섞이지 않게 한다."""
    if sys.platform.startswith("linux"):   # 부르는 쪽이 38번만 강제로 끝내도 일꾼이 남아 돌지 않게 한다
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != parent:         # 위 설정보다 먼저 부모가 죽었다
            os._exit(1)
    o3d.utility.random.seed(0)             # 타일마다 다시 고정: 어느 순서로 돌아도 같은 점을 뽑는다
    text, result = io.StringIO(), (None, None, None)
    try:
        with contextlib.redirect_stdout(text):
            entry, visual, collision = build(tile, PARALLEL_POISSON_THREADS)
        error, result = None, (entry, _pack(visual), _pack(collision))
    except Exception as e:
        traceback.print_exc()
        error = " ".join(f"{type(e).__name__}: {e}".split())
    conn.send((text.getvalue(), error, *result))
    conn.close()


def _exit_reason(code):
    if code >= 0:
        return f"종료 코드 {code}"
    try:
        return signal.Signals(-code).name
    except ValueError:
        return f"신호 {-code}"


def build_parallel(todo, build, workers):
    """타일을 한 번에 workers개까지, 타일마다 프로세스 하나로 만든다. build(타일, Poisson 스레드 수) → (보고 항목, 보기용, 충돌용)
    의 결과를 todo 순서로 돌려준다. 출력은 타일이 끝날 때 한꺼번에 낸다.

    일꾼은 fork로 띄워 점군을 복사 없이 같이 본다. 하나라도 실패하거나 죽으면 (메모리 부족, 세그폴트) 나머지를 내리고 바로 끝낸다.
    multiprocessing.Pool 은 일꾼이 죽으면 끝없이 기다리고, ProcessPoolExecutor 는 어느 타일이 죽었는지 알려 주지 않아서 쓰지 않는다."""
    ctx = mp.get_context("fork")
    waiting, running, done = list(todo), {}, {}   # running: {연결: (타일, 프로세스)}
    try:
        while waiting or running:
            while waiting and len(running) < workers:
                tile = waiting.pop(0)
                conn, child = ctx.Pipe(duplex=False)
                sys.stdout.flush()   # 안 비우면 일꾼이 버퍼에 남은 글을 한 번 더 낸다
                proc = ctx.Process(target=_tile_worker, args=(child, build, tile, os.getpid()))
                proc.start()
                child.close()        # 쓰는 쪽을 일꾼만 갖게 해야, 일꾼이 죽었을 때 읽는 쪽이 끝을 안다
                running[conn] = (tile, proc)
            for conn in mp.connection.wait(list(running)):
                tile, proc = running[conn]
                try:
                    text, error, entry, visual, collision = conn.recv()
                except EOFError:     # 결과를 보내지 못하고 죽었다
                    proc.join()
                    sys.exit(f"타일 {tile['name']} 의 일꾼이 죽었다 ({_exit_reason(proc.exitcode)})")
                print(text, end="", flush=True)
                if error:
                    sys.exit(f"타일 {tile['name']} 을 만들지 못했다: {error}")
                proc.join()
                conn.close()
                del running[conn]
                done[tile["name"]] = (entry, _unpack(visual), _unpack(collision))
                print(f"[동시] 타일 {len(done)}/{len(todo)}개 끝", flush=True)
    finally:
        for _, proc in running.values():
            proc.kill()
        for _, proc in running.values():
            proc.join()
    return [done[t["name"]] for t in todo]


def positive_int(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"1 이상이어야 한다: {text}")
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="data/ 아래 폴더 이름 (32번까지 마친 것)")
    parser.add_argument("--grid", help="타일 칸 수 가로x세로 (예: 2x2). 없으면 --tile-size 로 계산")
    parser.add_argument("--tile-size", type=float, default=TILE_SIZE, help=f"타일 한 변 목표 [m] (기본 {TILE_SIZE:g})")
    parser.add_argument("--overlap", type=float, default=OVERLAP, help=f"재구성할 때 타일 바깥으로 더 가져올 점 [m] (기본 {OVERLAP:g})")
    parser.add_argument("--depth", type=int, help="Poisson depth (기본: 칸 크기가 voxel에 가장 가깝게 자동)")
    parser.add_argument("--gt", help="정답 점 파일 (있으면 타일을 합친 보기용 메시의 정확도·완성도를 33번과 같게 잼)")
    parser.add_argument("--only", help="이 타일만 만든다 (쉼표로 여러 개). 시험용")
    parser.add_argument("--tile-workers", type=positive_int, default=1,
                        help="동시에 만들 타일 수 (기본 1 = 차례로). 2 이상이면 타일마다 프로세스를 하나 띄우고 Poisson은 스레드 하나로 돌린다. "
                             "타일 하나가 메모리를 몇 GB 쓰므로 남은 메모리에 맞춘다. fork가 있는 OS (리눅스)에서만 된다")
    parser.add_argument("--out", help="출력 폴더 (기본: data/<이름>/tiles)")
    parser.add_argument("--visual-total", type=int, help="타일 전체의 보기용 삼각형 목표. 타일 면적에 비례해 나눈다 (예: 단일 파일과 같게 1000000)")
    parser.add_argument("--collision-total", type=int, help="타일 전체의 충돌용 삼각형 상한. 타일 면적에 비례해 나눈다 (예: 100000)")
    parser.add_argument("--no-floor-patch", action="store_true", help="충돌용 메시의 바닥 구멍 패치를 넣지 않는다 (34번의 floor_patch)")
    parser.add_argument("--no-wall-skirt", action="store_true", help="벽 밑을 바닥까지 내리는 벽 치마를 넣지 않는다 (34번의 wall_skirt)")
    parser.add_argument("--density-quantile", type=float,
                        help=f"Poisson 밀도 trim: 점 밀도 하위 이 비율의 꼭짓점을 자른다 (기본 33번과 같은 {m33.DENSITY_QUANTILE}). "
                             "--with-objects 로 물체를 빼면 가짜 면이 줄어서 이 비율이 진짜 벽·천장 가장자리를 깎는다 (합성 방에서 구조물 완성도 96.4%%, 0.01 이면 99.8%%)")
    parser.add_argument("--gz", choices=["fortress", "harmonic"], default="fortress",
                        help="world.sdf 에 쓸 Gazebo 플러그인 이름 (fortress=ROS 2 Humble의 ign, harmonic=ROS 2 Jazzy의 gz). 기본 fortress")
    parser.add_argument("--with-objects", action="store_true",
                        help="43번이 만든 물체 모델(data/<이름>/objects/)을 월드에 include 하고, 그 물체의 점은 타일에서 뺀다")
    parser.add_argument("--floor-support", action="store_true",
                        help="타일마다 바닥 받침 상자(floor_support)를 넣는다. 기본은 뺀다: 받침 아랫면을 바닥으로 읽는 도구는 월드를 올려서 로봇이 못 걷는다")
    parser.add_argument("--texture-color", choices=["vertex", "scan"], default="vertex",
                        help="텍스처 색: vertex = 꼭짓점 색을 섞음, scan = 원본 점의 색 (31번 --color-cloud 가 있어야 한다. 삼각형도 줄어든다)")
    parser.add_argument("--fill-visual", action="store_true",
                        help="보기용 메시의 빈 곳을 메운다: 바닥 구멍에 색 있는 바닥 패치를 깔고, 면을 뒤에서 봐도 보이게 뒤집은 면을 한 벌 더 넣는다 "
                             "(보기용 삼각형이 두 배가 된다. --visual-total 은 뒤집기 전의 수다). 충돌용은 그대로다")
    parser.add_argument("--texture-px", type=int, default=TEXTURE_PX, help=f"타일 텍스처 한 변 목표 [px] (기본 {TEXTURE_PX}). 전체 픽셀을 단일 파일과 맞추려면 4096 / 타일 수의 제곱근")
    args = parser.parse_args()
    if args.tile_workers > 1 and "fork" not in mp.get_all_start_methods():
        parser.error("--tile-workers 2 이상은 fork가 있는 OS에서만 된다")
    o3d.utility.random.seed(0)   # 면 위에서 점을 뽑는 계산이 무작위라서, 같은 입력이면 표와 삼각형 수 선택이 같게 고정
    m34.TEXTURE_MAX = args.texture_px

    folder = DATA_DIR / args.name
    voxel = json.loads((folder / "inspect.json").read_text())["voxel"]
    pcd = o3d.io.read_point_cloud(str(folder / "normals.ply"))
    P = np.asarray(pcd.points)
    scan = load_color_cloud(folder) if args.texture_color == "scan" else None
    grid = [int(v) for v in args.grid.lower().split("x")] if args.grid else None
    tiles = make_tiles(P, args.tile_size, grid)
    keep, object_rows = np.ones(len(P), bool), []   # keep: 타일 재구성에 쓸 점 (구조물). 물체 모델이 된 덩어리의 점은 뺀다
    if args.with_objects:
        object_rows = json.loads((folder / "objects" / "objects.json").read_text())["objects"]
        keep = ~np.isin(np.load(folder / "objects.npz")["labels"], [r["id"] for r in object_rows])
        print(f"[물체] 모델 {len(object_rows)}개의 점 {int((~keep).sum()):,}개를 타일에서 뺀다 (구조물 점 {int(keep.sum()):,}개)")
    walls =[] if args.no_wall_skirt else m34.find_walls(P, np.asarray(pcd.normals))     # 벽은 점 전체에서 한 번만 찾는다 (타일에 걸친 벽을 같은 평면으로)
    print(f"[벽] 큰 수직 벽 평면 {len(walls)}장")
    todo = [t for t in tiles if not args.only or t["name"] in args.only.split(",")]
    out = Path(args.out) if args.out else folder / "tiles"
    print(f"[나누기] 점 {len(P):,}개, 타일 {len(tiles)}개 (만들 것 {len(todo)}개), 재구성에는 경계 바깥 {args.overlap:g} m까지 사용")
    for t in tiles:
        x0, y0, x1, y1 = t["bounds"]
        print(f"  {t['name']}: x {x0:.2f} ~ {x1:.2f}, y {y0:.2f} ~ {y1:.2f} ({x1 - x0:.1f} x {y1 - y0:.1f} m)")

    area = {t['name']: (t['bounds'][2] - t['bounds'][0]) * (t['bounds'][3] - t['bounds'][1]) for t in tiles}
    share = lambda total, name: int(total * area[name] / sum(area.values()))   # 타일 몫 (면적 비례)
    meshes, report = {}, dict(texture_color=args.texture_color, fill_visual=args.fill_visual, tiles=[], seams=[])
    t_all = time.time()

    def build_tile(t, n_threads=-1):
        """타일 하나를 만들어 파일로 쓰고 (보고 항목, 보기용 메시, 충돌용 메시)를 돌려준다."""
        t0 = time.time()
        b = t["bounds"]
        print(f"\n===== {t['name']} =====")
        pts_tile = P[in_bounds(P, b) & keep]
        ext = pcd.select_by_index(np.flatnonzero(in_bounds(P, b, args.overlap) & keep))
        P_ext = np.asarray(ext.points)
        # 바닥 구멍 검사에 쓸 점: 경계 칸이 반쯤 타일 밖으로 나가 구멍으로 잘못 세이지 않게 안쪽만
        P_floor = P[in_bounds(P, [b[0] + m34.FLOOR_CELL, b[1] + m34.FLOOR_CELL, b[2] - m34.FLOOR_CELL, b[3] - m34.FLOOR_CELL])]

        raw, depth, cell = poisson_trim(ext, voxel, args.depth, args.density_quantile, n_threads)
        print(f"[재구성] 점 {len(P_ext):,}개 (타일 안 {len(pts_tile):,}개), depth {depth} (칸 {cell * 100:.1f} cm): "
              f"삼각형 {len(raw.triangles):,}개 ({time.time() - t0:.0f}초)")
        mesh, rep = m34.clean(raw, P_ext, voxel)
        print("[정리] 지운 삼각형: " + ", ".join(f"{k} {v:,}" for k, v in rep.items()) + f" → {len(mesh.triangles):,}개")
        del raw

        print(f"\n[줄이기] {'삼각형(자른 뒤)':>16} | 정리한 메시에서 벗어난 거리 평균 / 95% | 바닥 구멍")
        vis_cap, col_cap = VISUAL_MAX, COLLISION_MAX
        vis_min = min(VISUAL_MAX, max(m34.VISUAL_MIN, int(VISUAL_DENSITY * (b[2] - b[0]) * (b[3] - b[1]))))
        why = f"{VISUAL_DENSITY:,}개/m² x 타일 면적"
        scan_min = FILL_SCAN_MIN if args.fill_visual else SCAN_VISUAL_MIN
        if scan is not None and vis_min > scan_min:
            vis_min, why = scan_min, "원본 점 색"
        if args.visual_total:   # 전체 목표를 면적 비례로 나눈 몫이 최소이자 상한
            vis_cap = vis_min = min(VISUAL_MAX, share(args.visual_total, t["name"]))
            why = f"전체 {args.visual_total:,}개 중 면적 몫"
        if args.collision_total:
            col_cap = min(COLLISION_MAX, share(args.collision_total, t["name"]))
        extra, aside = [n for n in (vis_cap, col_cap) if n < VISUAL_MAX], [scan_min] if scan is not None else []
        if args.fill_visual and vis_cap > FILL_VISUAL_MAX:   # aside 로 넣어야 충돌용이 그대로다
            vis_cap, vis_min = FILL_VISUAL_MAX, min(vis_min, FILL_VISUAL_MAX)
            aside.append(FILL_VISUAL_MAX)
        rows = make_table(mesh, b, P_floor, extra=extra, aside=aside)
        visual, v_ok = pick(rows, m34.VISUAL_TOL, vis_min, vis_cap)
        collision, c_ok = pick(rows, m34.COLLISION_TOL, 0, col_cap)
        print(f"[선택] 보기용 {len(visual.triangles):,}개 (최소 {vis_min:,}개 = {why}){'' if v_ok else ' (기준 5 mm를 못 맞춤: 예산 안에서 가장 큰 것)'}, "
              f"충돌용 {len(collision.triangles):,}개{'' if c_ok else ' (기준 2 cm를 못 맞춤: 예산 안에서 가장 큰 것)'}")
        if not args.no_floor_patch:   # 고른 충돌용 메시에서 구멍을 다시 찾는다. 패치 삼각형은 예산(col_cap) 밖에 더해진다
            before = m34.floor_hole_ratio(collision, P_floor)
            collision, n_patch, info = tile_floor_patch(collision, P, b)
            print(f"[바닥 패치] 충돌용 바닥 구멍 {before:.1%} → {m34.floor_hole_ratio(collision, P_floor):.1%}, "
                  f"바닥 점이 없는 자리(물체 밑 등) {info['unseen'] * m34.FLOOR_CELL ** 2:.1f} ㎡ 메움 "
                  f"(삼각형 +{n_patch:,}개 → {len(collision.triangles):,}개)"
                  + ("" if args.fill_visual else ". 보기용에는 넣지 않는다"))
        if walls:   # 벽 밑이 떠 있는 곳을 바닥까지: 충돌용과 보기용 둘 다 (라이다는 보기용을 본다)
            collision, visual, n_skirt, winfo = tile_wall_skirt(collision, visual, walls, b)
            print(f"[벽 치마] 바닥에서 떠 있는 열 {winfo['columns']}개 (폭 {winfo['length']:.1f} m)를 바닥까지 채움, "
                  f"{m34.SKIRT_MAX:g} m 넘게 떠서 둔 열 {winfo['refused']}개. 삼각형 +{n_skirt:,}개 (충돌용·보기용 각각)")

        if args.fill_visual:
            visual, n_fill, _ = tile_visual_floor(visual, P, b)
            print(f"[보기용 메우기] 바닥 패치 삼각형 +{n_fill:,}개, 뒷면까지 {2 * len(visual.triangles):,}개")

        floor_z = floor_level(pts_tile) if args.floor_support else None
        if floor_z is None:
            print("[바닥 받침] 넣지 않음 (--floor-support 로 넣는다)")
        else:
            print(f"[바닥 받침] 타일 전체 크기 상자, 윗면 z = {floor_z:+.3f} m (바닥 점 높이의 {FLOOR_PCT}% 지점)")
        size, sizes = write_tile(out / "models" / t["name"], t, visual, collision, floor_z,
                                 scan=None if scan is None else m34.near_scan(scan, b[:2], b[2:]), back_faces=args.fill_visual)
        print(f"[내보내기] 텍스처 {size} x {size} px, 파일 " + ", ".join(f"{k} {v:.1f} MB" for k, v in sorted(sizes.items())))
        entry = dict(name=t["name"], bounds=b, visual_triangles=len(visual.triangles) * (2 if args.fill_visual else 1),
                     collision_triangles=len(collision.triangles), texture_px=size, floor_support_z=floor_z,
                     visual_ok=v_ok, collision_ok=c_ok, mb=sizes, seconds=round(time.time() - t0))
        print(f"  ({time.time() - t0:.0f}초)")
        return entry, visual, collision

    if args.tile_workers > 1:
        print(f"[동시] 타일 {len(todo)}개를 한 번에 {args.tile_workers}개까지 만든다 (Poisson 스레드 {PARALLEL_POISSON_THREADS}개씩)")
        built = build_parallel(todo, build_tile, args.tile_workers)
    else:
        built = [build_tile(t) for t in todo]
    for entry, visual, collision in built:
        meshes[entry["name"]] = dict(visual=visual, collision=collision)
        report["tiles"].append(entry)

    # 이음매 확인
    if len(meshes) > 1:
        report["seams"] = seam_report(tiles, meshes)
        print("\n[이음매] 이웃 타일 경계선 위 점이 상대 타일 메시에서 떨어진 거리")
        for s in report["seams"]:
            mm = f"중앙값 {s['median_mm']:.1f} mm, 95% {s['p95_mm']:.1f} mm" if s["median_mm"] is not None else "-"
            print(f"  {s['pair']:34s} {s['kind']:9s} 점 {s['points']:>6,}개: {SEAM_OK * 100:g} cm 이내 {s['touch']:.0%}, "
                  f"{SEAM_GAP * 100:g} cm 넘게 먼 곳(건너편이 빔) {s['hole']:.0%} | 나머지의 {mm}")

    if args.gt and meshes:  # 타일로 나눠도 모양이 맞는지: 보기용 메시를 합쳐 34번과 같은 지표로
        gt = o3d.io.read_point_cloud(args.gt)
        G = np.asarray(gt.points)
        inside, _ = m33.footprint(G)
        merged = o3d.geometry.TriangleMesh()
        for m in meshes.values():
            merged += m["visual"]
        for r in object_rows:   # 물체 모델도 월드 자리에 놓고 합친다 (타일에서는 물체가 빠져 있다)
            m = o3d.io.read_triangle_mesh(str(folder / "objects" / "models" / r["name"] / "visual.obj"))
            merged += m.translate(r["pose"][:3])
        acc, comp, f = m33.evaluate(merged, gt, G[inside(G[:, :2])], inside)
        print(f"\n[정답 비교] 타일 보기용 메시를 합친 것: 정확도 {acc:.1%}, 완성도 {comp:.1%}, F {f:.1%}")
        report["gt"] = dict(accuracy=float(acc), completeness=float(comp), f=float(f))

    # 월드와 타일 경계 파일
    out.mkdir(parents=True, exist_ok=True)
    includes = "".join(f'    <include>\n      <uri>model://{t["name"]}</uri>\n      <name>{t["name"]}</name>\n    </include>\n'
                       for t in todo)
    for r in object_rows:   # 물체 모델: 폴더를 복사하고 원점을 놓을 자리(pose)와 함께 include
        shutil.copytree(folder / "objects" / "models" / r["name"], out / "models" / r["name"], dirs_exist_ok=True)
        includes += (f'    <include>\n      <uri>model://{r["name"]}</uri>\n      <name>{r["name"]}</name>\n'
                     f'      <pose>{" ".join(f"{v:g}" for v in r["pose"])}</pose>\n    </include>\n')
    if object_rows:
        shutil.copyfile(folder / "objects" / "objects.json", out / "objects.json")
    (out / "world.sdf").write_text(WORLD_SDF.format(world=WORLD.format(name=args.name.replace("/", "_")),
                                                    plugins=PLUGINS_HARMONIC if args.gz == "harmonic" else PLUGINS, includes=includes))
    lines = ",\n".join("    " + json.dumps(dict(model=t["name"], level=LEVEL, bounds=[float(v) for v in t["bounds"]]))
                       for t in todo)  # 타일 하나가 한 줄
    (out / "tiles.json").write_text('{\n  "schema": "world_tiles/v1",\n  "tiles": [\n' + lines + "\n  ]\n}\n")
    (out / "README.txt").write_text(README.format(name=args.name, n=len(todo), level=LEVEL,
                                                  support=README_SUPPORT if args.floor_support else README_NO_SUPPORT,
                                                  objects=README_OBJECTS.format(n=len(object_rows)) if object_rows else ""))
    vis_sum = sum(t["visual_triangles"] for t in report["tiles"])
    col_sum = sum(t["collision_triangles"] for t in report["tiles"])
    print(f"\n[월드] 타일 {len(todo)}개: 보기용 삼각형 합 {vis_sum:,}개 (예산 3,000만), 충돌용 합 {col_sum:,}개 → {out}/")
    print(f"  world.sdf, tiles.json, models/ ({time.time() - t_all:.0f}초)")
    report["totals"] = dict(visual_triangles=vis_sum, collision_triangles=col_sum)
    if object_rows:
        obj_vis, obj_col = (sum(r[k] for r in object_rows) for k in ("visual_triangles", "collision_triangles"))
        print(f"  + 물체 모델 {len(object_rows)}개: 보기용 삼각형 {obj_vis:,}개, 충돌용 {obj_col:,}개 (위 합계에는 안 들어 있다)")
        report["objects"] = dict(count=len(object_rows), visual_triangles=obj_vis, collision_triangles=obj_col)
    (folder / "tiles_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
