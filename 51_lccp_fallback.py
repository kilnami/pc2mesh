"""Mask3D가 배정하지 않은 영역을 LCCP 후보로 보완하는 제한된 실험.

기존 Mask3D 물체 라벨은 절대 수정하지 않는다. LCCP 후보의 80% 이상이 미배정이면
미배정 부분만 새 물체로 추가한다. 이 규칙은 정답을 읽기 전에 적용한다.
성공 물체 수만으로 과도한 조각 생성을 보상하지 않도록 예측 수·FP·물체 PQ도 보고한다.
"""
import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from common import DATA_DIR

ablation=importlib.import_module("46_s3dis_structure_ablation")
score=importlib.import_module("47_score_seg")
m42=ablation.m42


def add_uncovered(P, model, geometry, max_overlap=.2, min_points=m42.MIN_POINTS):
    assert len(P)==len(model)==len(geometry) and 0<=max_overlap<=1
    output=model.copy()
    occupied=model>=0
    next_id=int(model.max())+1 if occupied.any() else 0
    added=0
    for g in np.unique(geometry[geometry>=0]):
        candidate=geometry==g
        if occupied[candidate].mean()>max_overlap:
            continue
        selected=candidate & ~occupied
        if selected.sum()<min_points or np.ptp(P[selected],axis=0).max()<m42.MIN_SIZE:
            continue
        output[selected]=next_id
        next_id+=1; added+=1
    assert np.array_equal(output[occupied],model[occupied])
    return output,dict(added_clusters=added,added_points=int(((output>=0)&~occupied).sum()))


def count_predictions(labels, unit, valid):
    """Class-agnostic partition PQ at strict IoU > .5, after void filtering.

Ignore a predicted cluster if more than half its points are void, following
47's local convention. Filter before matching so TP+FP equals judged predictions.
This is not confidence-ranked AP or the official Mask3D benchmark.
"""
    pred=np.where(labels>=0,labels,-1)
    ids=score.judged_predictions(pred,valid)
    judged=np.where(np.isin(pred,ids),pred,-1)
    pairs=score.match(judged,unit,valid,.5)
    n_gt=len(np.unique(unit[(unit>=0)&valid]))
    tp=len(pairs); fp=len(ids)-tp; fn=n_gt-tp
    assert tp>=0 and fp>=0 and fn>=0
    iou_sum=sum(x[2] for x in pairs)
    denom=tp+.5*fp+.5*fn
    return dict(tp=tp,fp=fp,fn=fn,n_gt=n_gt,n_pred=len(ids),iou_sum=iou_sum,
                precision=tp/len(ids) if len(ids) else 0,recall=tp/n_gt if n_gt else 0,
                pq=iou_sum/denom if denom else 0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry-dir",type=Path,default=DATA_DIR/"s3dis_lccp_relaxed")
    p.add_argument("--geometry-key",default="voxel0.04_seed0.1_concavity30_smoothness1_color_weight0_min_merge3")
    p.add_argument("--max-overlap",type=float,default=.2)
    p.add_argument("--min-fallback-points",type=int,default=m42.MIN_POINTS)
    p.add_argument("--out",type=Path,default=DATA_DIR/"s3dis_lccp_fallback")
    args=p.parse_args(); assert args.out.resolve().is_relative_to(DATA_DIR.resolve())
    assert args.min_fallback_points>=m42.MIN_POINTS
    args.out.mkdir(parents=True,exist_ok=True)
    model_dir=DATA_DIR/"mask3d/voxel_002_final"
    rows=[]
    for name in ablation.DEFAULT_ROOMS:
        folder=DATA_DIR/name
        P=np.asarray(o3d.io.read_point_cloud(str(folder/"normals.ply")).points)
        geom_meta=json.loads((args.geometry_dir/f"{name}.json").read_text())
        model_meta=json.loads((model_dir/f"{name}_inference.json").read_text())
        input_hash=ablation.file_hash(folder/"normals.ply")
        assert input_hash==model_meta['input_sha256']==geom_meta['input_sha256'][f'{name}/normals.ply']
        with np.load(args.geometry_dir/f"{name}_{args.geometry_key}.npz") as a:
            geometry=a['labels']
        with np.load(model_dir/f"{name}_labels.npz") as a:
            model=a['mask3d_partition_dbscan']
        with np.load(DATA_DIR/"s3dis_gap_sweep/gap_0.04m"/f"{name}_labels.npz") as a:
            baseline=a['baseline']
        hybrid,added=add_uncovered(P,model,geometry,args.max_overlap,args.min_fallback_points)
        np.savez_compressed(args.out/f"{name}_labels.npz",labels=hybrid)
        # No GT has been used in the fallback rule above.
        cls_names,inst_names,cls,inst=m42.s3dis_labels(P,name)
        cn=np.array(cls_names+["(unmapped)"])[cls]
        initial=np.where(baseline>=0,m42.SMALL,baseline)
        unit=np.where(np.isin(cn,m42.S3DIS_OBJECTS),inst,-1)
        valid=np.isin(cn,m42.S3DIS_OBJECTS+m42.S3DIS_BASE)
        for u in np.unique(unit[unit>=0]):
            mine=unit==u
            if mine.sum()<m42.MIN_UNIT_POINTS:
                valid[mine]=False; unit[mine]=-1
        conditions={}
        for key,labels in (('dbscan_4cm',baseline),('lccp',geometry),('mask3d',model),('fallback',hybrid)):
            result=ablation.evaluate(P,labels,initial,cn,inst,inst_names)
            result['prediction_quality']=count_predictions(labels,unit,valid)
            conditions[key]=result
            print(name,key,json.dumps(dict(pass_count=result['summary']['ok'],**result['prediction_quality'])),flush=True)
        changes=ablation.compare_instances(conditions['mask3d']['instances'],conditions['fallback']['instances'])
        assert not any(r['before']=='ok' and r['after']!='ok' for r in changes)
        rows.append(dict(name=name,input_sha256=input_hash,conditions=conditions,added=added,changes=changes))
    totals={}
    for key in rows[0]['conditions']:
        stats=ablation.summarize([r for room in rows for r in room['conditions'][key]['instances']])
        q=[room['conditions'][key]['prediction_quality'] for room in rows]
        sums={k:sum(v[k] for v in q) for k in ('tp','fp','fn','n_gt','n_pred','iou_sum')}
        denom=sums['tp']+.5*sums['fp']+.5*sums['fn']
        sums.update(precision=sums['tp']/sums['n_pred'] if sums['n_pred'] else 0,
                    recall=sums['tp']/sums['n_gt'],pq=sums['iou_sum']/denom if denom else 0)
        totals[key]=dict(summary=stats,prediction_quality=sums)
    result=dict(created_at=datetime.now(timezone.utc).isoformat(),geometry_key=args.geometry_key,
                max_overlap=args.max_overlap,min_fallback_points=args.min_fallback_points,totals=totals,rooms=rows,
                metric_note="Micro-aggregated class-agnostic partition PQ; strict IoU>.5, majority-void predictions ignored before matching",
                code_sha256={p:ablation.file_hash(Path(__file__).parent/p) for p in ['51_lccp_fallback.py','47_score_seg.py','46_s3dis_structure_ablation.py']})
    (args.out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('TOTAL '+json.dumps(totals),flush=True)


if __name__=='__main__':
    main()
