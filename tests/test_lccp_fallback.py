import importlib

import numpy as np

m=importlib.import_module('51_lccp_fallback')


def test_fallback_preserves_model_and_rejects_mostly_covered_candidates():
    P=np.column_stack((np.arange(300)*.01,np.zeros((300,2))))
    model=np.full(300,-4,np.int32); model[:120]=5; model[150:160]=7
    geometry=np.repeat([0,1],150)
    out,stats=m.add_uncovered(P,model,geometry)
    assert np.array_equal(out[model>=0],model[model>=0])
    assert (out[120:150]==-4).all()
    assert (out[160:]==8).all() and stats==dict(added_clusters=1,added_points=140)
    assert (model[160:]==-4).all()
    strict,stats=m.add_uncovered(P,model,geometry,min_points=200)
    assert np.array_equal(strict,model) and stats['added_clusters']==0


def test_void_predictions_are_excluded_before_matching():
    labels=np.r_[np.full(12,0),np.full(4,1),np.full(4,2)]
    unit=np.r_[np.full(4,0),np.full(8,-1),np.full(4,1),np.full(4,-1)]
    valid=np.r_[np.ones(4,bool),np.zeros(8,bool),np.ones(8,bool)]
    result=m.count_predictions(labels,unit,valid)
    # First prediction is majority void, second matches, third is a false positive.
    assert (result['tp'],result['fp'],result['fn'],result['n_pred'])==(1,1,1,2)
    assert result['precision']==.5 and result['pq']==.5
