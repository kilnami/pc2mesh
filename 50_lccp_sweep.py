"""같은 구조물 제거 뒤 DBSCAN 대신 PCL Supervoxel+LCCP를 비교한다.

학습·정답 입력 없이 XYZ/기존 법선/RGB로 분할한다. 기본 실험은 색상 가중치 0.
기존 점 순서와 구조물 마스크, 최소 100점/15cm 조각 필터, 67개 평가 대상을 고정한다.
결과는 탐색 실험이며 검토하지 않은 방에 대한 검증 성능이 아니다.

bash deploy/lccp/build.sh
.venv/bin/python 50_lccp_sweep.py
"""
import argparse
import hashlib
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import time

import numpy as np
import open3d as o3d

from common import DATA_DIR

ablation = importlib.import_module("46_s3dis_structure_ablation")
m42 = ablation.m42
ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIGS = [dict(voxel=v, seed=s, concavity=10, smoothness=0.1, color_weight=0, min_merge=0)
                   for v in (0.02, 0.04) for s in (0.10, 0.20, 0.30)]


def config_name(config):
    return "_".join(f"{k}{v:g}" for k,v in config.items())


def run_native(P, N, C, config, binary, temp_root):
    """Native interface contains no semantic labels or instance ids."""
    assert P.shape == N.shape == C.shape and P.shape[1] == 3
    if not len(P):
        return np.zeros(0,np.uint32),np.zeros(0,np.uint32),dict(input_points=0,supervoxels=0,segments=0,unassigned=0,elapsed_seconds=0)
    rows = np.ascontiguousarray(np.hstack((P,N,C)), dtype="<f4")
    assert np.isfinite(rows).all() and (np.linalg.norm(N,axis=1)>1e-6).all()
    with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
        input_path, output_path = Path(tmp)/"input.bin", Path(tmp)/"labels.bin"
        with input_path.open("wb") as f:
            f.write(struct.pack("<Q",len(P)))
            f.write(rows.tobytes())
        args = [str(binary),str(input_path),str(output_path)]+[str(config[k]) for k in
                    ("voxel","seed","concavity","smoothness","color_weight","min_merge")]
        result = subprocess.run(args,check=True,capture_output=True,text=True,timeout=300)
        meta = json.loads(result.stdout.strip().splitlines()[-1])
        if result.stderr.strip():
            meta["stderr"] = result.stderr.strip()
        raw = output_path.read_bytes()
        assert len(raw)==8+8*len(P) and struct.unpack("<Q",raw[:8])[0]==len(P)
        arrays = np.frombuffer(raw, dtype="<u4",offset=8).reshape(2,len(P)).copy()
        return arrays[0],arrays[1],meta


def restore_labels(P, initial, native_labels):
    """PCL label 0 means unassigned. Preserve structure labels and input order."""
    rest = np.flatnonzero(initial==m42.SMALL)
    assert len(native_labels)==len(rest)
    output = initial.copy()
    ids, counts = np.unique(native_labels[native_labels>0],return_counts=True)
    next_id = 0
    for i in np.argsort(-counts,kind="stable"):
        selected = rest[native_labels==ids[i]]
        if len(selected)<m42.MIN_POINTS or np.ptp(P[selected],axis=0).max()<m42.MIN_SIZE:
            continue
        output[selected]=next_id
        next_id+=1
    assert np.array_equal(output[initial!=m42.SMALL],initial[initial!=m42.SMALL])
    return output


def run_room(name, configs, binary, out):
    folder = DATA_DIR/name
    paths = [folder/"normals.ply",folder/"raw/gt_points.npz",folder/"prepared_transform.txt"]
    hashes = {str(p.relative_to(DATA_DIR)):ablation.file_hash(p) for p in paths}
    baseline_path = DATA_DIR/"s3dis_gap_sweep/gap_0.04m"/f"{name}.json"
    baseline = json.loads(baseline_path.read_text())
    assert hashes==baseline["input_sha256"], "Baseline inputs changed"
    cloud = o3d.io.read_point_cloud(str(paths[0]))
    P,N,C = np.asarray(cloud.points),np.asarray(cloud.normals),np.asarray(cloud.colors)
    floor,wall,roof,_,_ = m42.split_structure(P,N)
    initial = np.full(len(P),m42.SMALL,np.int32)
    initial[roof],initial[wall],initial[floor]=m42.ROOF,m42.WALL,m42.FLOOR
    with np.load(baseline_path.with_name(name+"_labels.npz")) as old:
        expected = np.where(old["baseline"]>=0,m42.SMALL,old["baseline"])
        assert np.array_equal(initial,expected), "Structure removal changed"
    rest = initial==m42.SMALL
    predictions, metadata = {},{}
    for config in configs:
        key = config_name(config)
        started = time.perf_counter()
        sv,seg,meta = run_native(P[rest],N[rest],C[rest],config,binary,out)
        labels = restore_labels(P,initial,seg)
        meta.update(total_wall_seconds=time.perf_counter()-started,
                    retained_clusters=int(labels.max()+1) if (labels>=0).any() else 0,
                    assigned_points_after_filter=int((labels>=0).sum()))
        predictions[key],metadata[key]=labels,meta
        np.savez_compressed(out/f"{name}_{key}.npz",labels=labels,supervoxel_labels=sv,segment_labels=seg,
                            input_indices=np.flatnonzero(rest))
        print(f"{name} {key}: {meta['supervoxels']} patches -> {meta['retained_clusters']} clusters, {meta['total_wall_seconds']:.2f}s",flush=True)
    # Ground truth is loaded only after every prediction for this room is built.
    cls_names,inst_names,cls,inst=m42.s3dis_labels(P,name)
    cn=np.array(cls_names+["(unmapped)"])[cls]
    conditions={}
    for key,labels in predictions.items():
        result=ablation.evaluate(P,labels,initial,cn,inst,inst_names)
        result["native"]=metadata[key]
        result["changes_from_dbscan_4cm"]=ablation.compare_instances(baseline["conditions"]["baseline"]["instances"],result["instances"])
        conditions[key]=result
        print(f"SCORE {name} {key}: {json.dumps(result['summary'])}",flush=True)
    assert hashes=={str(p.relative_to(DATA_DIR)):ablation.file_hash(p) for p in paths}
    result=dict(name=name,input_sha256=hashes,structure_mask_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                total_points=len(P),conditions=conditions)
    (out/f"{name}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def draw_summary(summary,out):
    sweep=json.loads((DATA_DIR/"s3dis_gap_sweep/summary.json").read_text())
    mask=json.loads((DATA_DIR/"mask3d/voxel_002_final/evaluation.json").read_text())
    rows=[("DBSCAN 10cm",next(r for r in sweep["results"] if r["gap"]==.1)["totals"]["baseline"]),
          ("DBSCAN 4cm",next(r for r in sweep["results"] if r["gap"]==.04)["totals"]["baseline"]),
          ("Mask3D + within-mask DBSCAN",mask["totals"]["mask3d_partition_dbscan"])]
    for config in summary["configs"]:
        title=(f"LCCP v{config['voxel']*100:g}/s{config['seed']*100:g}cm, angle {config['concavity']:g}, "
               f"smooth {config['smoothness']:g}, merge {config['min_merge']:g}, RGB {config['color_weight']:g}")
        rows.append((title,summary["totals"][config_name(config)]))
    fig,ax=ablation.plt.subplots(figsize=(12,7))
    left=np.zeros(len(rows)); y=np.arange(len(rows))
    for metric,color in (("ok","#00846c"),("mixed","#df965a"),("low_recall","#8b7bb4"),("missing","#cbd5e1")):
        values=np.array([r[1][metric] for r in rows])
        ax.barh(y,values,left=left,color=color,label=metric.replace('_',' '))
        left+=values
    for i,(_,s) in enumerate(rows):
        ax.text(68,i,f"{s['ok']}/67 pass",va="center",fontsize=9)
    ax.set(yticks=y,yticklabels=[r[0] for r in rows],xlim=(0,80),xlabel="Ground-truth furniture instances")
    ax.invert_yaxis(); ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.11),ncol=4)
    ax.set_title("S3DIS: fixed structure removal, same 67 evaluation instances")
    fig.text(.02,.015,"Exploratory results on previously inspected rooms. Low recall is not necessarily fragmentation; inspect multiple_fragments too.",fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(out/"comparison.png",dpi=170); ablation.plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rooms",nargs="+",default=ablation.DEFAULT_ROOMS)
    p.add_argument("--out",type=Path,default=DATA_DIR/"s3dis_lccp_sweep")
    p.add_argument("--configs",type=Path,help="JSON list; optional follow-up configurations")
    p.add_argument("--binary",type=Path,default=DATA_DIR/"lccp_build/lccp")
    args=p.parse_args()
    assert args.out.resolve().is_relative_to(DATA_DIR.resolve())
    assert args.binary.is_file(), "First run bash deploy/lccp/build.sh"
    configs=json.loads(args.configs.read_text()) if args.configs else DEFAULT_CONFIGS
    assert configs and len({config_name(c) for c in configs})==len(configs)
    args.out.mkdir(parents=True,exist_ok=True)
    code_hashes={str(p.relative_to(ROOT)):ablation.file_hash(p) for p in
                 [Path(__file__),ROOT/"native/lccp.cpp",ROOT/"42_objects.py",ROOT/"46_s3dis_structure_ablation.py"]}
    rooms=[]
    for name in args.rooms:
        rooms.append(run_room(name,configs,args.binary.resolve(),args.out))
        totals={key:ablation.summarize([row for r in rooms for row in r["conditions"][key]["instances"]])
                for key in rooms[0]["conditions"]}
        summary=dict(created_at=datetime.now(timezone.utc).isoformat(),configs=configs,code_sha256=code_hashes,
                     binary_sha256=ablation.file_hash(args.binary),rooms=rooms,totals=totals,
                     fixed_parameters=dict(spatial_weight=.4,normal_weight=1,sanity_check=True,k_factor=0,
                                           structure_removal="42_objects.split_structure",min_points=m42.MIN_POINTS,
                                           min_size=m42.MIN_SIZE,evaluation_min_points=m42.MIN_UNIT_POINTS),
                     limitation="Previously inspected rooms; not held-out validation")
        (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print("TOTAL "+json.dumps(totals),flush=True)
    if args.rooms==ablation.DEFAULT_ROOMS:
        draw_summary(summary,args.out)


if __name__=="__main__":
    main()
