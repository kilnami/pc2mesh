"""pc2mesh run / check: 점군 하나를 월드 묶음으로.

번호 스크립트 (31 → 32 → [42 → 43] → 38)를 차례로 부르고, 그 둘레에 계약이 요구하는 것을 붙인다.
  작업 폴더   스크립트는 common.DATA_DIR 아래에 쓴다. 부를 때 PC2MESH_DATA_DIR 로 <작업 폴더>/data 를 준다 (저장소에 쓰지 않는다).
              비어 있던 폴더나 앞선 run 이 쓰던 폴더 (LOCK 파일이 있다)만 쓴다. 그래서 남의 파일을 지우지 않는다
  입력        읽기만 한다. 작업 폴더나 결과 폴더 안에 있으면 시작하지 않는다
  진행 줄     표준 출력에 한 줄에 JSON 하나 ({"progress": 0~1, "stage": 이름, "done": n, "total": m}). 다른 출력은 모두 표준 오류로 간다
  result.json 쓴 설정, 단계별 시간과 지표, 경고, 실패 사유 (pc2mesh_result/v1). 성공하든 실패하든 결과 폴더에 남는다.
              이 파일을 다 쓴 뒤에야 성공이다. 못 쓰면 1 로 끝나고 진행 줄의 1.0 도 나오지 않는다
  끝나는 값   0 성공, 1 단계 실패, 2 시작할 때 검사 실패, 143 취소 (사유는 표준 오류의 마지막 줄에도 쓴다)
  취소        SIGTERM 을 받으면 돌던 스크립트를 내리고 끝난다. 띄운 프로세스는 모두 같은 프로세스 그룹에 있다

단계 안의 진행 (타일, 물체, SAM 3 그림 수)은 스크립트의 출력 글에서 읽는다. 글이 바뀌면 단계 안 진행만 안 나온다.
"""
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

try:
    import fcntl
except ImportError:   # Windows
    fcntl = None

from . import __version__
from .config import INPUT_EXTS, ConfigError, load

ROOT = Path(__file__).resolve().parent.parent   # 번호 스크립트가 있는 저장소
RESULT_SCHEMA = "pc2mesh_result/v1"
WORLD_DIR = "world"                             # 결과 폴더 안의 월드 묶음
LOCK = ".pc2mesh-run.lock"                      # 작업 폴더 하나에 run 하나. run 이 쓰는 폴더라는 표시이기도 해서 끝나도 지우지 않는다
RESULT, RESULT_TMP = "result.json", "result.json.tmp"
WORLD_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,99}")
KILL_AFTER = 8.0                                # 취소: 스크립트가 SIGTERM 뒤 이만큼 안 끝나면 강제로 끝낸다 [초]
EXIT_OK, EXIT_STAGE, EXIT_CHECK, EXIT_CANCEL = 0, 1, 2, 128 + signal.SIGTERM

# 단계 무게: progress 를 나누는 비율. GPU_PC 에서 잰 시간 (2026-12-22, 타일 4개: 24 / 414 / 54 / 2 / 542 초)을 둥글린 것
WEIGHTS = dict(prepare=2, normals=36, segment=10, objects=2, tiles=48, validate=2)

SCRIPTS = dict(prepare="31_prepare.py", normals="32_clean_normals.py", objects="43_object_models.py", tiles="38_tiles.py")
SEGMENT_SCRIPTS = dict(sam3="42_objects_sam3.py", geometry="42_objects.py")

PROBE_CUDA = ("import sys, torch\n"
              "if not torch.cuda.is_available():\n"
              "    sys.exit('CUDA 를 쓸 수 없다')\n")
PROBE_SAM3 = PROBE_CUDA + ("from transformers import Sam3Model, Sam3Processor\n"
                           "from huggingface_hub import try_to_load_from_cache\n"
                           "if not isinstance(try_to_load_from_cache('facebook/sam3', 'config.json'), str):\n"
                           "    sys.exit('facebook/sam3 가중치가 HF 캐시에 없다')\n")


class CheckError(Exception):
    """시작할 때 검사에서 걸렸다 (끝나는 값 2)."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class StageError(Exception):
    """단계가 실패했다 (끝나는 값 1)."""

    def __init__(self, stage, code, message, metrics=None, items=None):
        super().__init__(message)
        self.stage, self.code, self.metrics, self.items = stage, code, metrics, items


class Cancelled(BaseException):
    """SIGTERM 이나 Ctrl-C 로 멈췄다."""


def log(message):
    print(message, file=sys.stderr, flush=True)


def version():
    """pc2mesh 의 판, git 커밋, 커밋하지 않은 고침이 있나. git 저장소가 아니면 커밋이 비어 있다."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))   # 추적하지 않는 파일도 센다
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "", False
    return dict(version=__version__, commit=commit, dirty=dirty)


def libraries(cfg):
    """계산마다 쓴 라이브러리와 판."""
    out = {}
    for key, name in cfg["libraries"].items():
        try:
            out[key] = dict(name=name, version=importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            raise CheckError("libraries." + key, f"libraries.{key}: 이 파이썬에 {name} 이 없다 ({sys.executable})")
    return out


def data_name(input_path, world_name=None):
    """작업 폴더 안 data/<이름>. 38번이 월드 이름을 <이름>_world 로 짓는다. 월드 이름을 받지 않았으면 파일 이름에서 영문·숫자·밑줄만 남긴다."""
    if world_name:
        return world_name.removesuffix("_world") or world_name
    stem = re.sub(r"[^A-Za-z0-9_]+", "_", Path(input_path).stem).strip("_")
    if not stem:
        return "scan"
    return stem if stem[0].isalpha() else "scan_" + stem


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe(python, code, what):
    """GPU 파이썬에서 짧은 코드를 돌려 본다. 안 되면 CheckError."""
    try:
        r = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=300,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CheckError("gpu.python", f"gpu.python: {what} 확인이 실패했다 ({python}): {e}")
    if r.returncode != 0:
        last = ((r.stderr or r.stdout).strip().splitlines() or ["출력 없음"])[-1]
        raise CheckError("gpu.python", f"gpu.python: {what} 을 쓸 수 없다 ({python}): {last[-300:]}")


def check(cfg, deep=False):
    """설정이 가리키는 것이 이 장비에 있는지 본다. deep 이면 쓰지 않을 수도 있는 GPU 까지 돌려 본다 (check 명령)."""
    objects = cfg["objects"]["enabled"]
    needed = [SCRIPTS["prepare"], SCRIPTS["normals"], SCRIPTS["tiles"]]
    if objects:
        needed += [SEGMENT_SCRIPTS[cfg["objects"]["method"]], SCRIPTS["objects"]]
    missing = [s for s in needed if not (ROOT / s).is_file()]
    if missing:
        raise CheckError("scripts", f"pc2mesh 저장소에 스크립트가 없다 ({', '.join(missing)}): {ROOT}")
    libs = libraries(cfg)
    gpu = cfg["gpu"]["python"]
    if gpu:
        if not (Path(gpu).is_file() and os.access(gpu, os.X_OK)):
            raise CheckError("gpu.python", f"gpu.python: 실행할 수 있는 파일이 아니다 ({gpu})")
        if objects and cfg["objects"]["method"] == "sam3":
            _probe(gpu, PROBE_SAM3, "torch (CUDA)·transformers 의 SAM 3·facebook/sam3 가중치")
        elif deep:
            _probe(gpu, PROBE_CUDA, "torch (CUDA)")
    return libs


def _same_or_inside(path, folder):
    """path 가 folder 이거나 그 안에 있나. 링크는 적힌 자리와 가리키는 자리를 둘 다 본다."""
    real = Path(os.path.realpath(folder))
    return any(Path(p) == real or real in Path(p).parents
               for p in (os.path.realpath(path), os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))))


def _claim_out(out, work):
    """결과 폴더를 맡는다. 없거나 비어 있어야 한다. 여기서 걸리면 그 폴더에는 아무것도 쓰지 않는다."""
    if _same_or_inside(out, work) or _same_or_inside(work, out):
        raise CheckError("out", f"결과 폴더와 작업 폴더가 겹친다 (서로 밖에 있어야 한다): {out}, {work}")
    try:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise CheckError("out", f"결과 폴더가 비어 있지 않다: {out}")
        open(out / RESULT_TMP, "x").close()   # 같은 결과 폴더로 동시에 시작한 run 가운데 하나만 지나간다
    except FileExistsError:
        raise CheckError("out", f"결과 폴더가 폴더가 아니거나 다른 run 이 쓰고 있다: {out}")
    except OSError as e:
        raise CheckError("out", f"결과 폴더에 쓸 수 없다: {out} ({e.strerror or e})")


def _check_input(input_path, config_path, work, out):
    if not input_path.is_file():
        raise CheckError("input", f"점군 파일이 없다: {input_path}")
    if input_path.suffix.lower() not in INPUT_EXTS:
        raise CheckError("input", f"점군 파일은 {' '.join(INPUT_EXTS)} 가운데 하나다: {input_path.name}")
    for what, path, code in (("점군 파일", input_path, "input"), ("설정 파일", config_path, "config")):
        for where, folder in (("작업", work), ("결과", out)):
            if _same_or_inside(path, folder):   # 작업 폴더의 중간 결과는 다시 돌릴 때 지운다
                raise CheckError(code, f"{what}이 {where} 폴더 안에 있다 (밖에 두어야 한다): {path}")


def _claim_work(work):
    """작업 폴더를 맡고 잠근 파일을 돌려준다. 잠금은 운영체제가 쥐므로 run 이 어떻게 죽어도 풀린다.
    스크립트에도 물려줘서, run 만 강제로 죽고 스크립트가 남아 쓰고 있으면 잠겨 있다."""
    path = work / LOCK
    try:
        work.mkdir(parents=True, exist_ok=True)
        if not path.exists() and any(p.name != LOCK for p in work.iterdir()):
            raise CheckError("work", f"작업 폴더가 비어 있지 않고 앞선 run 이 쓰던 폴더도 아니다 (안의 것을 지울 수 있어서 쓰지 않는다): {work}")
        f = open(path, "a+", encoding="utf-8")
    except OSError as e:
        raise CheckError("work", f"작업 폴더를 쓸 수 없다: {work} ({e.strerror or e})")
    try:
        if fcntl is None:
            log("이 OS 에서는 작업 폴더를 잠그지 못한다. 같은 작업 폴더로 run 을 둘 돌리지 않는다")
        else:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for d in (work / "data", *(work / "data").glob("*")):
            if d.is_symlink():   # 링크를 따라가 남의 폴더에 쓰거나 지우지 않는다
                raise CheckError("work", f"작업 폴더 안의 {d} 가 링크다")
        f.truncate(0)
        f.write(f"{os.getpid()}\n")   # 사람이 볼 것. 잠금은 이 값으로 정하지 않는다
        f.flush()
    except BlockingIOError:
        f.close()
        raise CheckError("work", f"이 작업 폴더에서 다른 run 이 돌고 있다: {work}")
    except OSError as e:
        f.close()
        raise CheckError("work", f"작업 폴더를 잠그지 못했다: {work} ({e.strerror or e})")
    except CheckError:
        f.close()
        raise
    return f


class Progress:
    """진행 줄. progress 는 줄어들지 않는다."""

    def __init__(self, stages, out=None):
        self.out = out or sys.stdout
        self.total = sum(WEIGHTS[s] for s in stages)
        self.base, acc = {}, 0
        for s in stages:
            self.base[s] = acc
            acc += WEIGHTS[s]
        self.last, self.sent = 0.0, None

    def emit(self, stage, done=None, total=None):
        if stage == "done":
            p = 1.0
        else:
            frac = min(done / total, 1.0) if total else 0.0
            p = min((self.base[stage] + WEIGHTS[stage] * frac) / self.total, 0.999)   # 1.0 은 다 끝났을 때만
        line = {"progress": round(max(p, self.last), 3), "stage": stage}
        if total:
            line.update(done=int(done), total=int(total))
        if line == self.sent:
            return
        self.sent, self.last = line, line["progress"]
        self.out.write(json.dumps(line) + "\n")
        self.out.flush()


class Run:
    """run 한 번의 상태: 설정, 폴더, 돌고 있는 스크립트, 모인 경고."""

    def __init__(self, cfg, input_path, work, out, world_name=None, lock=None):
        self.cfg, self.input, self.work, self.out, self.lock = cfg, input_path, work, out, lock
        self.name = data_name(input_path, world_name)
        self.world_name = world_name or self.name + "_world"
        self.data = work / "data"
        self.folder = self.data / self.name        # 스크립트가 쓰는 data/<이름>
        self.warnings, self.child, self.progress = [], None, None
        self.env = {k: v for k, v in os.environ.items() if k != "PC2MESH_GPU_PYTHON"}   # 값은 설정 파일에서만 온다
        self.env.update(PC2MESH_DATA_DIR=str(self.data))   # common.py 가 읽는다
        self.env.update(TQDM_DISABLE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
                        PYTHONDONTWRITEBYTECODE="1")   # 저장소와 GPU 파이썬 쪽에 __pycache__ 도 쓰지 않는다

    def warn(self, code, stage, message):
        self.warnings.append(dict(code=code, stage=stage, message=message))
        log(f"[경고] {code}: {message}")

    def command(self, script, *args):
        """pc2mesh 파이썬으로 번호 스크립트를 돌리는 명령."""
        return [sys.executable, str(ROOT / script), *args]

    def script(self, stage, argv, env=None, on_line=None):
        """스크립트 하나를 돌리고 출력을 표준 오류로 넘긴다. 실패하면 마지막 출력 줄을 사유로 쓴다."""
        name = next((Path(a).name for a in argv if a.endswith(".py")), Path(argv[0]).name)
        log("$ " + " ".join(argv))
        try:
            p = subprocess.Popen(argv, cwd=ROOT, env=env or self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                 pass_fds=(self.lock.fileno(),) if self.lock and fcntl else ())
        except OSError as e:
            raise StageError(stage, stage + ".spawn", f"{name} 을 띄우지 못했다: {e}")
        self.child, last = p, ""
        try:
            for line in p.stdout:
                line = line.rstrip()
                if line:
                    last = line
                    log(line)
                    if on_line:
                        on_line(line)
            code = p.wait()
        except BaseException:   # 취소·오류: 돌던 스크립트를 내린다
            stop(p)
            raise
        finally:
            self.child = None
        if code != 0:
            raise StageError(stage, stage + ".exit", f"{name} 이 {code} 로 끝났다: {last[-300:] or '출력 없음'}")

    def read_json(self, stage, rel):
        path = self.folder / rel
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise StageError(stage, stage + ".output", f"{SCRIPTS.get(stage, stage)} 의 결과 {rel} 을 읽지 못했다: {e}")


def _stat(pid):
    """리눅스 /proc/<pid>/stat 에서 (부모 pid, 시작 시각, 상태). 없으면 None."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            rest = f.read().rsplit(")", 1)[1].split()
        return int(rest[1]), rest[19], rest[0]
    except (OSError, IndexError, ValueError):
        return None


def _descendants(pid):
    """pid 가 띄운 프로세스와 그 자손: [(pid, 시작 시각)]. /proc 이 없는 OS 에서는 빈 목록."""
    try:
        rows = {int(d): _stat(d) for d in os.listdir("/proc") if d.isdigit()}
    except OSError:
        return []
    out, todo = [], [pid]
    while todo:
        parent = todo.pop()
        for q, row in rows.items():
            if row and row[0] == parent:
                out.append((q, row[1]))
                todo.append(q)
    return out


def _running(pid, start):
    """그 프로세스가 아직 도나. 시작 시각을 같이 봐서 pid 를 물려받은 다른 프로세스와 헷갈리지 않는다."""
    row = _stat(pid)
    return bool(row) and row[1] == start and row[2] != "Z"


def _signal(pid, sig):
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def stop(p):
    """스크립트와 그것이 띄운 프로세스 (32번이 부르는 GPU 파이썬)에 SIGTERM 을 보내고 기다린다. KILL_AFTER 안에 안 끝난 것은 강제로 끝낸다.
    플랫폼은 프로세스 그룹 전체에 신호를 보내지만, run 혼자 신호를 받아도 남는 프로세스가 없게 한다."""
    if p.poll() is not None:
        return
    others = _descendants(p.pid)
    p.terminate()
    for pid, start in others:
        if _running(pid, start):
            _signal(pid, signal.SIGTERM)
    deadline = time.monotonic() + KILL_AFTER
    while time.monotonic() < deadline and (p.poll() is None or any(_running(*o) for o in others)):
        time.sleep(0.05)
    if p.poll() is None:
        p.kill()
    for pid, start in others:
        if _running(pid, start):
            _signal(pid, signal.SIGKILL)
    p.wait()


def _num(v):
    return repr(float(v))


def _round(v, digits=3):
    """지표에 적을 수: 소수 셋째 자리까지 (목록이면 원소마다)."""
    if isinstance(v, float):
        return round(v, digits)
    return [_round(x, digits) for x in v] if isinstance(v, list) else v


# ── 단계. 저마다 (지표, 항목별 수치) 를 돌려준다 ──

def _texture_color(r):
    """원본 점 색을 텍스처에 쓰면 38·43번에 줄 인자. 기본 (꼭짓점 색)이면 빈 목록."""
    return ["--texture-color", "scan"] if r.cfg["tiles"]["texture_color"] == "scan" else []


def _fill_visual(r):
    """보기용 메시의 빈 곳을 메우면 38·43번에 줄 인자."""
    return ["--fill-visual"] * r.cfg["tiles"]["fill_visual"]


def stage_prepare(r):
    c = r.cfg["prepare"]
    r.script("prepare", r.command(SCRIPTS["prepare"], str(r.input), "--name", r.name, "--no-view",
                               "--voxel", _num(c["voxel"]), f"--up={c['up']}", "--scale", _num(c["scale"]),
                               *["--color-cloud"] * bool(_texture_color(r))))
    info = r.read_json("prepare", "inspect.json")
    keys = ("points_raw", "points", "voxel", "size_m", "height_m", "tilt_deg", "has_colors")
    metrics = {k: _round(info[k]) for k in keys if k in info}
    if r.cfg["objects"]["enabled"] and r.cfg["objects"]["method"] == "sam3" and info.get("has_colors") is False:
        # 42_objects_sam3.py 가 같은 까닭으로 멈춘다. 법선 단계 (몇 분)를 돌기 전에 여기서 알린다
        raise StageError("prepare", "prepare.no_colors", "색이 없는 점군은 objects.method sam3 으로 물체를 나눌 수 없다 "
                         "(objects.enabled 를 끄거나 method 를 geometry 로 한다)", metrics)
    if r.cfg["objects"]["reflection"] and info.get("has_colors") is False:
        raise StageError("prepare", "prepare.no_colors", "색이 없는 점군은 objects.reflection 을 쓸 수 없다 (환경맵을 스캔 색으로 만든다)", metrics)
    return metrics, None


def stage_normals(r):
    c, gpu = r.cfg["normals"], r.cfg["gpu"]["python"]
    argv = r.command(SCRIPTS["normals"], r.name, "--no-view", "--sensor-height", _num(c["sensor_height"]),
                  "--scene", c["scene"], "--final", c["final"])
    if c["radius"] is not None:
        argv += ["--radius", _num(c["radius"])]
    fallback = []
    r.script("normals", argv, env={**r.env, "PC2MESH_GPU_PYTHON": gpu} if gpu else r.env,
             on_line=lambda line: "CPU로 한다" in line and fallback.append(line.strip()))
    if not (r.folder / "normals.ply").is_file():
        raise StageError("normals", "normals.output", f"{SCRIPTS['normals']} 이 normals.ply 를 만들지 않았다")
    radius = c["radius"] or r.read_json("prepare", "inspect.json").get("recommended", {}).get("normal_radius")
    metrics = dict(visibility="gpu" if gpu and not fallback else "cpu", radius=_round(radius, 4))   # radius 를 비웠으면 31번의 추천값을 쓴다
    try:   # 32번이 출력 글로만 내는 값을 저장한 배열에서 다시 센다. 못 읽으면 지표만 빠진다
        import numpy as np

        seen = np.load(r.folder / "virtual_choice.npz")["seen"]
        metrics.update(points=int(len(seen)), unseen_ratio=round(float(1 - seen.mean()), 4),
                       disagree_ratio=round(float(np.load(r.folder / "disagree.npy").mean()), 4))
    except Exception as e:   # noqa: BLE001
        log(f"  (법선 지표를 읽지 못했다: {e})")
    if fallback:
        r.warn("normals.gpu_fallback", "normals", fallback[0])
    return metrics, None


def stage_segment(r):
    c, method = r.cfg["segment"], r.cfg["objects"]["method"]
    views = {}
    if method == "sam3":   # torch 가 있는 파이썬으로 바로 돌린다 (폴더를 인자로 받는다. 그 파이썬에는 open3d 가 없다)
        argv = [r.cfg["gpu"]["python"], str(ROOT / SEGMENT_SCRIPTS["sam3"]), str(r.folder),
                "--cam-spacing", _num(c["cam_spacing"]), "--max-views", str(c["max_views"]), "--cam-height", _num(c["cam_height"]),
                "--min-views", str(c["min_views"]), "--min-coverage", _num(c["min_coverage"])]
        pattern = re.compile(r"그림 (\d+)/(\d+):")

        def on_line(line):
            m = pattern.search(line)
            if m:
                views["total"] = int(m[2])
                r.progress.emit("segment", int(m[1]), int(m[2]))
    else:
        argv, on_line = r.command(SEGMENT_SCRIPTS["geometry"], r.name, "--gap", _num(c["gap"])), None
    r.script("segment", argv, on_line=on_line)
    if not (r.folder / "objects.npz").is_file():
        raise StageError("segment", "segment.output", f"{SEGMENT_SCRIPTS[method]} 이 objects.npz 를 만들지 않았다")
    found = r.read_json("segment", "objects.json").get("objects", [])
    metrics = dict(method=method, candidates=len(found))
    if views:
        metrics["views"] = views["total"]
    return metrics, None


def stage_objects(r):
    state = dict(total=0, done=0)
    start, one = re.compile(r"이상 (\d+)개를 모델로 만든다"), re.compile(r"^\s+f1_obj_\d+:")

    def on_line(line):
        m = start.search(line)
        if m:
            state.update(total=int(m[1]), done=0)
        elif state["total"] and one.match(line):
            state["done"] += 1
        else:
            return
        r.progress.emit("objects", state["done"], state["total"])

    r.script("objects", r.command(SCRIPTS["objects"], r.name, "--min-points", str(r.cfg["objects"]["min_points"]),
                                  *_texture_color(r), *_fill_visual(r), *["--reflection"] * r.cfg["objects"]["reflection"]), on_line=on_line)
    rows = r.read_json("objects", "objects/objects.json").get("objects", [])
    keys = ("points", "visual_triangles", "collision_triangles", "texture_px", "roughness")
    items = [dict(id=row["name"], **{k: row[k] for k in keys if k in row}) for row in rows]
    metrics = dict(models=len(rows), visual_triangles=sum(row.get("visual_triangles", 0) for row in rows),
                   collision_triangles=sum(row.get("collision_triangles", 0) for row in rows))
    if not rows:
        r.warn("objects.none", "objects", "물체 분리를 켰지만 물체 모델이 0개다. 물체가 있으면 구조물 타일에 한 덩어리로 남았다")
    return metrics, items or None


def _name_world(sdf, made, wanted):
    """38번이 폴더 이름으로 지은 월드 이름을 부르는 쪽이 정한 이름으로 바꾼다."""
    text = sdf.read_text(encoding="utf-8")
    old = f'<world name="{made}">'
    if text.count(old) != 1:
        raise StageError("tiles", "tiles.output", f"{SCRIPTS['tiles']} 이 쓴 world.sdf 에 {old} 가 없다")
    if made != wanted:
        sdf.write_text(text.replace(old, f'<world name="{wanted}">'), encoding="utf-8")


def stage_tiles(r):
    c = r.cfg["tiles"]
    argv = r.command(SCRIPTS["tiles"], r.name, "--gz", r.cfg["world"]["gazebo"], "--tile-size", _num(c["tile_size"]),
                  "--overlap", _num(c["overlap"]), "--texture-px", str(c["texture_px"]), "--density-quantile", _num(c["density_quantile"]),
                  "--tile-workers", str(r.cfg["run"]["tile_workers"]), *_texture_color(r), *_fill_visual(r))
    for key, flag in (("grid", "--grid"), ("depth", "--depth"), ("visual_total", "--visual-total"), ("collision_total", "--collision-total")):
        if c[key] is not None:
            argv += [flag, str(c[key])]
    argv += ["--with-objects"] * r.cfg["objects"]["enabled"] + ["--no-floor-patch"] * (not c["floor_patch"])
    argv += ["--no-wall-skirt"] * (not c["wall_skirt"]) + ["--floor-support"] * c["floor_support"]

    state = dict(total=0, started=0, finished=0)
    todo, header = re.compile(r"\(만들 것 (\d+)개\)"), re.compile(r"^===== \S+ =====$")
    at_once, finished = r.cfg["run"]["tile_workers"] > 1, re.compile(r"^\[동시\] 타일 (\d+)/\d+개 끝$")

    def on_line(line):
        m = todo.search(line)
        if m:
            state["total"] = int(m[1])
        elif at_once and state["total"] and (m := finished.match(line)):   # 동시에 만들면 머리 줄이 타일이 끝날 때 나온다
            state["finished"] = int(m[1])
        elif not at_once and state["total"] and header.match(line):   # 타일 머리 줄이 나오면 앞 타일이 끝난 것이다
            state["started"] += 1
            state["finished"] = state["started"] - 1
        else:
            return
        r.progress.emit("tiles", state["finished"], state["total"])

    r.script("tiles", argv, on_line=on_line)
    made = r.folder / "tiles"
    if not (made / "world.sdf").is_file():
        raise StageError("tiles", "tiles.output", f"{SCRIPTS['tiles']} 이 타일 월드를 만들지 않았다 (world.sdf 없음)")
    report = r.read_json("tiles", "tiles_report.json")
    _name_world(made / "world.sdf", r.name + "_world", r.world_name)
    shutil.move(str(made), str(r.out / WORLD_DIR))
    rows, totals = report.get("tiles", []), report.get("totals", {})
    keys = ("seconds", "visual_triangles", "collision_triangles", "texture_px")
    items = [dict(id=row["name"], **{k: row[k] for k in keys if k in row}) for row in rows]
    for row in rows:
        if row.get("visual_ok") is False:
            r.warn("tiles.visual_fit", "tiles", f"{row['name']}: 보기용 메시가 기준 (거리 95% 5 mm, 바닥 구멍 +1%p) 가운데 하나를 못 맞춰 예산 안에서 가장 큰 것을 골랐다")
        if row.get("collision_ok") is False:
            r.warn("tiles.collision_fit", "tiles", f"{row['name']}: 충돌용 메시가 기준 (거리 95% 2 cm, 바닥 구멍 +1%p) 가운데 하나를 못 맞춰 예산 안에서 가장 큰 것을 골랐다")
    seams = report.get("seams", [])
    metrics = dict(tiles=len(rows), visual_triangles=totals.get("visual_triangles"), collision_triangles=totals.get("collision_triangles"),
                   seams=len({row.get("pair") for row in seams}))
    touch = [row["touch"] for row in seams if row.get("kind") == "visual" and isinstance(row.get("touch"), (int, float))]
    if touch:   # 이웃 타일의 보기용 메시가 경계에서 맞닿은 비율 가운데 가장 낮은 것 (38번의 이음매 표)
        metrics["seam_touch_min"] = round(min(touch), 4)
    return metrics, items or None


def stage_validate(r):
    from .validate import validate_world   # numpy 를 쓴다. 여기 와서야 불러온다

    result = validate_world(r.out / WORLD_DIR, r.cfg["validation"]["budget"])
    errors = [p for p in result["problems"] if p["severity"] == "error"]
    for p in result["problems"]:
        if p["severity"] == "warning":
            r.warn("validate." + p["code"].replace(".", "_"), "validate", p["message"])
        else:
            log(f"[실패] {p['code']}: {p['message']}")
    s = result["stats"]
    metrics = dict(budget=result["policy"]["budget"], errors=len(errors), warnings=len(result["problems"]) - len(errors), models=s["models"],
                   visual_triangles=s["visual_triangles"], collision_triangles=s["collision_triangles"])
    items = [dict(id=p["code"], severity=p["severity"], message=p["message"], **({"model": p["model"]} if "model" in p else {}))
             for p in result["problems"]] or None
    if errors:
        more = f" (그 밖에 {len(errors) - 1}건)" if len(errors) > 1 else ""
        raise StageError("validate", "validate." + errors[0]["code"].replace(".", "_"),
                         f"월드 묶음이 계약에 맞지 않는다: {errors[0]['message']}{more}", metrics, items)
    return metrics, items


STAGES = dict(prepare=stage_prepare, normals=stage_normals, segment=stage_segment, objects=stage_objects,
              tiles=stage_tiles, validate=stage_validate)


def _world_summary(world, name):
    tiles = json.loads((world / "tiles.json").read_text(encoding="utf-8")).get("tiles", [])
    objects = []
    if (world / "objects.json").is_file():
        objects = json.loads((world / "objects.json").read_text(encoding="utf-8")).get("objects", [])
    return dict(dir=WORLD_DIR, name=name, tiles=len(tiles), objects=len(objects))


def _write_result(out, result):
    """result.json 을 한 번에 바꿔 넣는다. 읽는 쪽은 다 쓴 파일만 본다."""
    tmp = out / RESULT_TMP
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out / RESULT)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class Job:
    """run 한 번에서 결과 파일에 남길 것과, 끝날 때 놓아줄 것."""

    def __init__(self):
        self.result = dict(schema=RESULT_SCHEMA, ok=False, pc2mesh=version(), input=None, config=None, libraries=None, seconds=0,
                           stages=[], world=None, warnings=[], error=None)
        self.writable, self.lock, self.progress = False, None, None

    @property
    def stage(self):
        return self.result["stages"][-1]["id"] if self.result["stages"] else "check"


def _convert(job, input_path, work, out, config_path, world_name, stdout):
    """시작할 때 검사 (결과 폴더 → 설정 → 입력 → 작업 폴더 → 장비)를 하고 단계를 차례로 돌린다."""
    result = job.result
    _claim_out(out, work)
    job.writable = True   # 여기서부터는 실패해도 result.json 을 남긴다
    try:
        cfg = result["config"] = load(config_path)
    except ConfigError as e:
        raise CheckError("config", str(e))
    if world_name is not None and not WORLD_NAME.fullmatch(world_name):
        raise CheckError("world_name", f"월드 이름은 영문으로 시작하고 영문·숫자·밑줄만 100자까지 쓴다: {world_name!r}")
    _check_input(input_path, config_path, work, out)
    job.lock = _claim_work(work)
    result["libraries"] = check(cfg)
    state = Run(cfg, input_path, work, out, world_name, job.lock)
    state.warnings = result["warnings"]
    about = result["pc2mesh"]
    log(f"pc2mesh {about['version']} ({about['commit'][:12] or 'git 저장소 아님'}{' + 커밋하지 않은 고침' if about['dirty'] else ''}), 작업 폴더 {work}")
    if state.folder.exists():   # 앞선 run 이 남긴 중간 결과가 섞이지 않게
        log(f"작업 폴더에 남은 {state.folder} 를 지운다")
        shutil.rmtree(state.folder)
    state.data.mkdir(parents=True, exist_ok=True)

    stages = ["prepare", "normals"] + ["segment", "objects"] * cfg["objects"]["enabled"] + ["tiles", "validate"]
    state.progress = job.progress = Progress(stages, stdout)
    result["input"] = dict(name=input_path.name, bytes=input_path.stat().st_size, sha256=_sha256(input_path))
    for sid in stages:
        entry = dict(id=sid, state="failed", seconds=0.0)
        result["stages"].append(entry)
        state.progress.emit(sid)
        t0, metrics, items = time.time(), None, None
        try:
            metrics, items = STAGES[sid](state)
        except StageError as e:   # 실패한 단계도 그때까지 모은 수치는 남긴다
            metrics, items = e.metrics, e.items
            raise
        finally:
            entry["seconds"] = round(time.time() - t0, 1)
            if metrics:
                entry["metrics"] = metrics
            if items:
                entry["items"] = items
        entry["state"] = "done"
    result["world"] = _world_summary(out / WORLD_DIR, state.world_name)


def run(input_path, work, out, config_path, world_name=None, stdout=None):
    """점군 하나를 월드 묶음으로 만든다. 끝나는 값을 돌려준다."""
    t_start = time.time()
    # 스크립트는 저장소에서 돌므로 상대 경로를 여기서 푼다
    input_path, work, out, config_path = (Path(os.path.abspath(p)) for p in (input_path, work, out, config_path))
    job = Job()
    result = job.result

    def on_term(_signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # 내리는 동안 한 번 더 와도 (워커와 플랫폼 도구가 둘 다 보낸다) 정리를 끝낸다
        raise Cancelled()

    old = signal.signal(signal.SIGTERM, on_term)
    try:
        try:
            _convert(job, input_path, work, out, config_path, world_name, stdout)
            code, error = EXIT_OK, None
        except CheckError as e:
            code, error = EXIT_CHECK, dict(stage="check", code="check." + e.code.replace(".", "_"), message=str(e))
        except StageError as e:
            code, error = EXIT_STAGE, dict(stage=e.stage, code=e.code, message=str(e))
        except Exception as e:   # 스크립트 결과가 뜻밖의 모양이거나 껍데기가 틀렸다. 그래도 result.json 과 사유는 남긴다
            log(traceback.format_exc().rstrip())
            code, error = EXIT_STAGE, dict(stage=job.stage, code=job.stage + ".internal",
                                           message=f"pc2mesh run 안의 오류 ({job.stage}): {type(e).__name__}: {e}")
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # 결과를 쓰는 동안 오는 신호는 넘긴다 (곧 끝난다)
    except (Cancelled, KeyboardInterrupt):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        code, error = EXIT_CANCEL, dict(stage=job.stage, code="cancelled", message="취소됐다")
    last = "취소됐다 (SIGTERM)" if code == EXIT_CANCEL else error and error["message"]
    if error:
        result["world"] = None
    result.update(ok=code == EXIT_OK, error=error, seconds=round(time.time() - t_start, 1))
    if job.writable:
        try:
            _write_result(out, result)
        except (OSError, TypeError, ValueError) as e:
            why = f"result.json 을 쓰지 못했다: {out / RESULT} ({e})"
            if code == EXIT_OK:   # 결과를 남기지 못했으면 성공이 아니다
                code, last = EXIT_STAGE, why
            else:
                log(why)
    if job.lock is not None:
        job.lock.close()
    if code == EXIT_OK:
        w = result["world"]
        last = (f"끝: 월드 {w['name']}, 타일 {w['tiles']}개, 물체 모델 {w['objects']}개, 경고 {len(result['warnings'])}건, "
                f"{result['seconds']:g}초 → {out}")
        try:
            job.progress.emit("done")   # 결과가 다 남은 뒤에 알린다
        except OSError as e:
            log(f"진행 줄을 쓰지 못했다: {e}")
    log(last)   # 실패 사유는 표준 오류의 마지막 줄
    signal.signal(signal.SIGTERM, old)
    return code


def check_command(config_path, stdout=None):
    """pc2mesh check --config: 시작할 때 검사만 한다. 문제가 없으면 0, 있으면 2."""
    try:
        try:
            cfg = load(config_path)
        except ConfigError as e:
            raise CheckError("config", str(e))
        libs = check(cfg, deep=True)
    except CheckError as e:
        log(str(e))
        return EXIT_CHECK
    print(json.dumps(dict(ok=True, pc2mesh=version(), config=cfg, libraries=libs), ensure_ascii=False, indent=1), file=stdout or sys.stdout)
    log("설정과 준비 상태에 문제가 없다")
    return EXIT_OK
