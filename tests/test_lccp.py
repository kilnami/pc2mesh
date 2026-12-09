"""Verify the native adapter's point mapping and separation without GT input."""
import importlib
from pathlib import Path

import numpy as np
import pytest

m=importlib.import_module("50_lccp_sweep")


def test_restore_preserves_structure_unassigned_and_point_order():
    p=np.column_stack((np.arange(204)*.02,np.zeros((204,2))))
    initial=np.full(204,m.m42.SMALL,np.int32)
    initial[[0,203]]=[m.m42.FLOOR,m.m42.WALL]
    original=initial.copy()
    raw=np.r_[np.full(100,7),0,np.full(101,19)].astype(np.uint32)
    labels=m.restore_labels(p,initial,raw)
    assert np.array_equal(initial,original)
    assert labels[0]==m.m42.FLOOR and labels[-1]==m.m42.WALL
    assert labels[101]==m.m42.SMALL
    assert (labels[1:101]>=0).all() and (labels[102:203]>=0).all()
    assert labels[1]!=labels[102]


def test_native_disconnected_surfaces_do_not_merge(tmp_path):
    binary=m.DATA_DIR/"lccp_build/lccp"
    if not binary.exists(): pytest.skip("Build PCL adapter first")
    x,y=np.meshgrid(np.linspace(0,.5,26),np.linspace(0,.5,26))
    plane=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    P=np.vstack((plane,plane+[2,0,0]))
    N=np.tile([0,0,1],(len(P),1)); C=np.zeros_like(P)
    order=np.random.default_rng(7).permutation(len(P))
    sv,labels,meta=m.run_native(P[order],N[order],C[order],m.DEFAULT_CONFIGS[1],binary,tmp_path)
    assert len(labels)==len(P) and meta['input_points']==len(P)
    assert (labels>0).mean()>.9
    left=set(labels[(P[order,0]<1)&(labels>0)])
    right=set(labels[(P[order,0]>1)&(labels>0)])
    assert left and right and left.isdisjoint(right)
