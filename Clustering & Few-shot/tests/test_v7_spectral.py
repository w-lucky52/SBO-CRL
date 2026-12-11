import numpy as np
import pytest
from response_selection.spectral import SpectralCalibration

def test_formula():
    x=np.array([[2.,0.],[-2.,0.],[0.,1.],[0.,-1.]])
    s=SpectralCalibration.fit(x)
    np.testing.assert_allclose(s.transform(x),x*(np.array([2.,.5])+.125)**(-.25))

def test_center():
    x=np.arange(20.).reshape(10,2)
    s=SpectralCalibration.fit(x,alpha=0)
    np.testing.assert_allclose(s.transform(x),x-x.mean(0))

def test_batch_independent():
    rng=np.random.default_rng(3); x=rng.normal(size=(20,4)); t=rng.normal(size=(10,4)); s=SpectralCalibration.fit(x)
    np.testing.assert_allclose(s.transform(t)[:2],s.transform(t[:2])); assert not s.operator.flags.writeable and not s.mean.flags.writeable

def test_rank_deficient():
    x=np.arange(10.)[:,None]*np.ones((1,4)); assert np.isfinite(SpectralCalibration.fit(x).transform(x)).all()

@pytest.mark.parametrize('x',[np.ones((5,3)),np.ones((1,3)),np.array([[np.nan,1],[0,1]]),np.zeros((0,3)),np.ones(3)])
def test_bad_fit(x):
    with pytest.raises(ValueError): SpectralCalibration.fit(x)

@pytest.mark.parametrize('kw',[{'alpha':-.1},{'alpha':.6},{'ridge_ratio':0},{'ridge_ratio':float('nan')}])
def test_bad_params(kw):
    with pytest.raises(ValueError): SpectralCalibration.fit(np.arange(10.).reshape(5,2),**kw)

def test_bad_transform():
    s=SpectralCalibration.fit(np.arange(10.).reshape(5,2))
    with pytest.raises(ValueError): s.transform(np.ones((2,3)))
    with pytest.raises(ValueError): s.transform([[np.inf,0]])
