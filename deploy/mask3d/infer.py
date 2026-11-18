"""Inference only: RGB/XYZ input, no ground-truth labels or instance ids.

Save voxel predictions and the exact inverse map to the input point order.
The local evaluator separately turns overlapping masks into a partition.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import hydra
import MinkowskiEngine as ME
import numpy as np
import open3d as o3d
from omegaconf import OmegaConf
import torch


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rooms", nargs="+")
    p.add_argument("--data", type=Path, default=Path("/data"))
    p.add_argument("--out", type=Path, default=Path("/output"))
    p.add_argument("--checkpoint", type=Path, default=Path("/data/mask3d/checkpoints/area1_from_scratch.ckpt"))
    p.add_argument("--color-stats", type=Path, default=Path("/data/mask3d/Area_1_color_mean_std.json"))
    p.add_argument("--voxel-size", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--query-chunk-size", type=int, default=0)
    p.add_argument("--disable-cudnn", action="store_true")
    args = p.parse_args()
    assert args.voxel_size > 0 and torch.cuda.is_available()
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
    args.out.mkdir(parents=True, exist_ok=True)
    stats = json.loads(args.color_stats.read_text())
    assert stats["excluded_area"] == 1
    mean, std = np.asarray(stats["mean"]), np.asarray(stats["std"])
    cfg = OmegaConf.create(dict(general=dict(num_targets=14, train_on_segments=False),
                               data=dict(voxel_size=args.voxel_size, in_channels=3, num_labels=13)))
    cfg.model = OmegaConf.load("/opt/Mask3D/conf/model/mask3d.yaml")
    # Hydra 1.3 recurses by default; Mask3D instantiates its own backbone.
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    raw_state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("model."): value for key, value in raw_state.items() if key.startswith("model.")}
    model.load_state_dict(state, strict=True)
    del checkpoint, raw_state, state
    model.eval().cuda()
    if args.query_chunk_size:
        from chunk_attention import enable_chunked_cross_attention
        enable_chunked_cross_attention(model, args.query_chunk_size)
    metadata = dict(checkpoint_sha256=sha256(args.checkpoint), color_stats_sha256=sha256(args.color_stats),
                    model_source_sha256=sha256("/opt/Mask3D/models/mask3d.py"),
                    config=OmegaConf.to_container(cfg, resolve=True), torch_version=torch.__version__,
                    cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(0), seed=args.seed,
                    query_chunk_size=args.query_chunk_size,
                    cudnn_enabled=torch.backends.cudnn.enabled,
                    inference_script_sha256=sha256(__file__))
    print(json.dumps(metadata), flush=True)
    for name in args.rooms:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        path = args.data / name / "normals.ply"
        cloud = o3d.io.read_point_cloud(str(path))
        points, colors = np.asarray(cloud.points), np.asarray(cloud.colors)
        assert len(points) and colors.shape == points.shape
        # Official preprocessing uses uint8 RGB then (RGB/255 - mean)/std.
        rgb8 = np.clip(colors * 255, 0, 255).astype(np.uint8)
        features = ((rgb8.astype(np.float32) / 255.0 - mean) / std).astype(np.float32)
        coordinates = np.floor(points / args.voxel_size).astype(np.int32)
        _, unique, inverse = ME.utils.sparse_quantize(coordinates=coordinates, return_index=True, return_inverse=True)
        unique, inverse = np.asarray(unique), np.asarray(inverse)
        coords = ME.utils.batched_coordinates([coordinates[unique]], dtype=torch.int32)
        sparse = ME.SparseTensor(features=torch.from_numpy(features[unique]), coordinates=coords, device="cuda")
        assert np.array_equal(sparse.C[:, 1:].cpu().numpy(), coordinates[unique]), "Sparse tensor changed point order"
        raw_coordinates = torch.as_tensor(points[unique], dtype=torch.float32, device="cuda")
        print(f"{name}: {len(points)} input points, {len(unique)} voxels", flush=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            result = model(sparse, raw_coordinates=raw_coordinates, is_eval=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        logits = result["pred_logits"][0].detach().cpu().numpy()
        masks = result["pred_masks"][0].detach().cpu().numpy()
        peak = torch.cuda.max_memory_allocated()
        # Float32 predictions preserve the original mask threshold and ordering.
        np.savez_compressed(args.out / f"{name}_raw.npz", class_logits=logits, mask_logits=masks,
                            inverse=inverse.astype(np.int32), unique=unique.astype(np.int32),
                            voxel_xyz=points[unique].astype(np.float32))
        room_meta = dict(metadata, room=name, input_sha256=sha256(path), total_points=len(points),
                         voxels=len(unique), forward_seconds=elapsed, peak_gpu_allocated_bytes=peak,
                         created_at=datetime.now(timezone.utc).isoformat())
        (args.out / f"{name}_inference.json").write_text(json.dumps(room_meta, indent=2))
        print(f"{name}: saved, forward={elapsed:.2f}s, peak={peak/1024**3:.2f} GiB", flush=True)
        del result, sparse, raw_coordinates, masks, logits
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
