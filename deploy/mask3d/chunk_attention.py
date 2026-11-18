"""Bound inference attention memory by splitting independent query rows.

Every query still attends to every original key/value. No points are sampled,
and model weights, voxel size and per-query softmax domains are unchanged.
"""
from functools import partial

import torch


def forward_chunked(query, key, value, *, original, chunk_size,
                    attn_mask=None, key_padding_mask=None, **kwargs):
    # Used only by Mask3D cross-attention, whose caller discards attention weights.
    outputs = []
    for start in range(0, query.shape[0], chunk_size):
        stop = start + chunk_size
        mask = None if attn_mask is None else attn_mask[..., start:stop, :]
        out, _ = original(query[start:stop], key, value, attn_mask=mask,
                          key_padding_mask=key_padding_mask, need_weights=False)
        outputs.append(out)
    return torch.cat(outputs, dim=0), None


def enable_chunked_cross_attention(model, chunk_size):
    assert not model.training and chunk_size > 0
    for decoder in model.cross_attention:
        for layer in decoder:
            attention = layer.multihead_attn
            assert not attention.batch_first and attention.dropout == 0
            attention.forward = partial(forward_chunked, original=attention.forward, chunk_size=chunk_size)
