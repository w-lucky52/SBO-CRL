import numpy as np
import pytest
from response_selection.candidate import ResponseCandidate,row_unit
from response_selection import centered_pearson,build_groups,select_indices,vrn_transform
from response_selection.spectral import SpectralCalibration

@pytest.fixture
def data():
    r=np.random.default_rng(42)
    return r.normal(size=(40,12)),r.normal(size=(23,12)),r.normal(size=(12,8))

@pytest.mark.parametrize('selector',['off','response','random'])
@pytest.mark.parametrize('compensation',[True,False])
def test_reference(data,selector,compensation):
    f,x,t=data
    model=ResponseCandidate.fit(f,selector=selector,compensation=compensation,texts=t,selection_seed=7000)
    sim,_=centered_pearson(f)
    idx=select_indices(selector,n_texts=12,keep_count=6,response_sim=sim,texts=t,selection_seed=7000)
    cnt,w,_=build_groups(sim,idx,'count' if compensation else 'none')
    np.testing.assert_array_equal(model.indices,idx)
    np.testing.assert_array_equal(model.counts,cnt)
    for task,ff,xx in [('cluster',row_unit(f[:,idx]*w),row_unit(x[:,idx]*w)),('fewshot',vrn_transform(f[:,idx],f[:,idx],cnt),vrn_transform(f[:,idx],x[:,idx],cnt))]:
        np.testing.assert_array_equal(model.transform(x,task=task,calibrated=False),xx)
        z=SpectralCalibration.fit(ff).transform(xx)
        z=row_unit(z) if task=='cluster' else z.astype(np.float32)
        np.testing.assert_array_equal(model.transform(x,task=task),z)
        np.testing.assert_array_equal(model.transform_selected(x[:,idx],task=task),z)

@pytest.mark.parametrize('task',['cluster','fewshot'])
def test_inference_isolation(data,task):
    f,x,_=data
    m=ResponseCandidate.fit(f)
    expected=m.transform(x,task=task)
    np.testing.assert_allclose(expected[:3],m.transform(x[:3],task=task),atol=1e-6)
    f[:]=0
    np.testing.assert_array_equal(expected,m.transform(x,task=task))
    assert not m.indices.flags.writeable and not m.counts.flags.writeable

@pytest.mark.parametrize('task',['cluster','fewshot'])
def test_disable(data,task):
    f,x,_=data
    a=ResponseCandidate.fit(f,spectral=False);b=ResponseCandidate.fit(f)
    np.testing.assert_array_equal(a.transform(x,task=task),b.transform(x,task=task,calibrated=False))

@pytest.mark.parametrize('kwargs',[{'retention':0},{'retention':.01},{'selector':'other'},{'selector':'random'},{'compensation':1}])
def test_bad_config(data,kwargs):
    with pytest.raises((ValueError,TypeError)): ResponseCandidate.fit(data[0],**kwargs)

def test_bad_transform(data):
    f,x,_=data;m=ResponseCandidate.fit(f)
    with pytest.raises(ValueError):m.transform(x[:,:3],task='cluster')
    with pytest.raises(ValueError):m.transform(x,task='other')
    with pytest.raises(ValueError):m.transform(np.full_like(x,np.nan),task='cluster')
