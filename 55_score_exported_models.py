"""Score actual exported visual/collision surfaces in their world SDF poses.

GT is used only for evaluation. Nearest-world-surface assignments are a
scan-supported proxy, not volumetric mesh IoU or unseen-surface ground truth.
"""
import argparse
import importlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import open3d as o3d
from world_mesh import geometry_mesh, pose_matrix, resolve_uri
from package_validation import validate_package

b = importlib.import_module('54_benchmark_objects')
m47 = importlib.import_module('47_score_seg')


def read_instances(pkg, kind):
    world = ET.parse(pkg / 'world.sdf').getroot().find('world')
    result = {}
    for inc in world.findall('include'):
        name = inc.findtext('name')
        base = resolve_uri(inc.findtext('uri'), pkg, pkg)
        model = ET.parse(base / 'model.sdf').getroot().find('model')
        transform = pose_matrix(inc) @ pose_matrix(model)
        mesh = o3d.geometry.TriangleMesh()
        for link in model.findall('link'):
            for element in link.findall(kind):
                part = geometry_mesh(element.find('geometry'), pkg, base)
                mesh += part.transform(transform @ pose_matrix(link) @ pose_matrix(element))
        if not len(mesh.triangles):
            raise ValueError(f'Empty {name}/{kind}')
        result[name] = mesh
    return result


def surface_assignment(meshes, points, names_to_ids, tolerance):
    scene = o3d.t.geometry.RaycastingScene()
    lookup = {}
    for name, mesh in meshes.items():
        gid = scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        lookup[gid] = names_to_ids.get(name, -1)
    query = scene.compute_closest_points(o3d.core.Tensor(points, dtype=o3d.core.float32))
    distance = np.linalg.norm(query['points'].numpy() - points, axis=1)
    gids = query['geometry_ids'].numpy()
    assigned = np.full(len(points), -1, dtype=int)
    for gid, identifier in lookup.items():
        assigned[(gids == gid) & (distance <= tolerance)] = identifier
    return assigned, distance


def coverage(mesh, points):
    if not len(points):
        return None
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    d = scene.compute_distance(o3d.core.Tensor(points, dtype=o3d.core.float32)).numpy()
    return dict(points=len(points), within_3cm=float((d <= .03).mean()),
                within_5cm=float((d <= .05).mean()), p95_m=float(np.percentile(d, 95)))


def run(root):
    output = dict(metric='Scan points assigned to nearest saved world surface within 3/5 cm; IoU > .5',
                  limitations=['Not volumetric mesh IoU; no GT for unseen or intentionally filled surfaces.',
                               'S3DIS eligible classes/void rules follow 47_score_seg and 54_benchmark_objects.',
                               'Previously inspected scenes, not held-out generalization.'], rooms={})
    executions = json.loads((root / 'runs.json').read_text())
    retries = root / 'retry_runs.json'
    all_attempts = executions + (json.loads(retries.read_text()) if retries.exists() else [])
    output['build_attempts'] = all_attempts
    latest = {r['name']: r for r in all_attempts}
    for execution in latest.values():
        name = execution['name']
        if execution['exit_code'] != 0:
            output['rooms'][name] = dict(build_failed=True, execution=execution)
            continue
        pkg = root / name
        validation = validate_package(pkg)
        P = np.asarray(o3d.io.read_point_cloud(f'data/{name}/normals.ply').points)
        labels = np.load(root / 'inputs' / f'{name}_labels.npz')['labels']
        gt = m47.synth_gt(P, name) if name == 'synth_clutter' else m47.s3dis_gt(P, name, 'instance')
        rows = json.loads((pkg / 'objects.json').read_text())['objects']
        names_to_ids = {r['name']: r['id'] for r in rows}
        retained = np.where(np.isin(labels, list(names_to_ids.values())), labels, -1)
        room = dict(validation=validation, execution=execution, saved_objects=len(rows),
                    input_membership=b.measure(retained, gt), methods={}, models=[])
        assignments = {}
        meshes = {kind: read_instances(pkg, kind) for kind in ['visual', 'collision']}
        for kind in meshes:
            assert set(names_to_ids).issubset(meshes[kind])
            for tol in [.03, .05]:
                assigned, distances = surface_assignment(meshes[kind], P, names_to_ids, tol)
                key = f'{kind}_{int(tol*100)}cm'
                assignments[key] = assigned
                room['methods'][key] = b.measure(assigned, gt)
                room['methods'][key]['world_point_coverage'] = float((distances <= tol).mean())
                np.savez_compressed(root / f'{name}_{key}_assignment.npz', labels=assigned)
        for row in rows:
            identifier = row['id']; own = labels == identifier
            valid = ~gt['void']; overlaps = []
            for target in room['input_membership']['instances']:
                mine = valid & (gt['inst'] == target['gt_id'])
                count = int((own & mine).sum())
                if not count:
                    continue
                overlaps.append(dict(gt_name=target['name'], gt_id=target['gt_id'], intersection=count,
                                     source_recall=count/int(mine.sum()),
                                     source_purity=count/max(int((own & valid).sum()), 1),
                                     source_iou=count/int((mine | (own & valid)).sum())))
            item = dict(model=row['name'], source_id=identifier, source_points=int(own.sum()),
                        source_void_fraction=float(gt['void'][own].mean()),
                        gt_overlaps=sorted(overlaps, key=lambda r: -r['intersection']))
            item['saved_surface_matches'] = {}
            item['eligible_for_scoring'] = {}
            for key, assigned in assignments.items():
                item['eligible_for_scoring'][key] = bool(identifier in m47.judged_predictions(assigned, valid))
                predicted = (assigned == identifier) & valid
                candidates = []
                for target in room['input_membership']['instances']:
                    mine = valid & (gt['inst'] == target['gt_id'])
                    intersection = int((mine & predicted).sum())
                    if intersection:
                        candidates.append(dict(gt_name=target['name'], intersection=intersection,
                            recall=intersection/int(mine.sum()), purity=intersection/int(predicted.sum()),
                            iou=intersection/int((mine | predicted).sum())))
                item['saved_surface_matches'][key] = sorted(candidates, key=lambda r: -r['iou'])
            for kind in meshes:
                item[kind] = dict(triangles=len(meshes[kind][row['name']].triangles),
                                  source_coverage=coverage(meshes[kind][row['name']], P[own]),
                                  gt_coverage={r['gt_name']: coverage(meshes[kind][row['name']], P[valid & (gt['inst']==r['gt_id'])])
                                               for r in overlaps})
            room['models'].append(item)
        output['rooms'][name] = room
        (root / f'{name}_mesh_evaluation.json').write_text(json.dumps(room, indent=2))
        (root / 'mesh_evaluation.json').write_text(json.dumps(output, indent=2))
        print(name, 'saved', len(rows), {k:(v['ap_detail']['0.5']['tp'], v['table_tp'], v['table_gt']) for k,v in room['methods'].items()}, flush=True)
    return output

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(parser.parse_args().root)
