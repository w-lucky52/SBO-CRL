import numpy as np
import pytest
from response_selection.synthesis import SynthesisCandidate, choose_basis, project, _normalize

@pytest.fixture
def data():
    r=np.random.default_rng(42)
    return r.normal(size=(60,16)),r.normal(size=(12,16)),r.normal(size=(31,16))

@pytest.mark.parametrize('method',['anchor','pca'])
@pytest.mark.parametrize('task',['cluster','fewshot'])
def test_direct_and_batch(data,method,task):
    i,t,x=data
    m=SynthesisCandidate.fit(i,t,method=method,rank=6)
    y=m.project(x)
    np.testing.assert_array_equal(m.transform_projected(y,task=task),m.transform(x,task=task))
    np.testing.assert_allclose(m.transform(x,task=task),np.vstack([m.transform(z[None,:],task=task) for z in x]),atol=2e-6,rtol=2e-5)
    assert not m.texts.flags.writeable and not m.mean_direction.flags.writeable
    assert m.rank==6

@pytest.mark.parametrize('method',['anchor','pca'])
def test_full_rank(data,method):
    i,t,x=data
    f=project(i,t).astype(float); y=project(x,t).astype(float)
    p,_=choose_basis(f,rank=len(t),method=method)
    a=p.T@np.ones(len(t))/np.sqrt(len(t)); fp=f@p; yp=y@p
    mu=fp[:,0].mean() if method=='anchor' else (fp@a).mean()
    for task in ['cluster','fewshot']:
        z=_normalize(yp,task,method,len(t),a,mu)@p.T
        ref=y/np.linalg.norm(y,axis=1,keepdims=True) if task=='cluster' else (y-f.mean())/y.std(1,ddof=1,keepdims=True)
        np.testing.assert_allclose(z,ref,atol=3e-7)

@pytest.mark.parametrize('method',['anchor','pca'])
def test_rank_and_no_spectral(data,method):
    i,t,x=data; f=project(i,t)
    p,c=choose_basis(f,threshold=.8,method=method)
    k=p.shape[1]; assert c[k-2]>=.8 and (k==2 or c[k-3]<.8)
    m=SynthesisCandidate.fit(i,t,threshold=.8,method=method,spectral=False)
    assert m.rank==k
    np.testing.assert_array_equal(m.transform(x,task='fewshot'),m.transform(x,task='fewshot',calibrated=False))

@pytest.mark.parametrize('kw',[{'rank':2.5},{'rank':1},{'rank':True},{'threshold':0},{'threshold':np.nan},{'method':'bad'},{'spectral':1}])
def test_invalid_fit(data,kw):
    i,t,x=data
    with pytest.raises(ValueError): SynthesisCandidate.fit(i,t,**kw)

def test_invalid_inputs(data):
    i,t,x=data; m=SynthesisCandidate.fit(i,t,rank=6)
    for bad in [x[:,:3],np.zeros_like(x),np.full_like(x,np.nan)]:
        with pytest.raises(ValueError):m.transform(bad,task='cluster')
    with pytest.raises(ValueError):m.transform_projected(np.ones((5,7)),task='cluster')
    with pytest.raises(ValueError):m.transform(x,task='bad')
    with pytest.raises(ValueError):SynthesisCandidate.fit(np.ones_like(i),t)

def test_reference_projection(data):
    i,t,x=data; m=SynthesisCandidate.fit(i,t,rank=6); p,_=choose_basis(project(i,t),rank=6)
    np.testing.assert_allclose(m.project(x),project(x,t)@p,rtol=1e-5,atol=2e-6)
