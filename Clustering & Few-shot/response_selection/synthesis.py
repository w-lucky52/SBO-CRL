"""Frozen V8 synthesis: calibration-only fit, compact text projection.
The anchored directions are linear combinations, not individual text prompts.
"""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
import torch
from .spectral import SpectralCalibration, matrix
from .candidate import readonly, row_unit


def project(images, texts):
    """Float32 dot products; do not normalize synthesized text vectors."""
    i, t = (np.ascontiguousarray(v,dtype=np.float32) for v in (images,texts))
    if any(v.ndim!=2 or min(v.shape)<1 or not np.isfinite(v).all() for v in (i,t)):
        raise ValueError('expected nonempty finite feature matrix')
    if i.shape[1] != t.shape[1]:
        raise ValueError('feature dimension mismatch')
    with torch.no_grad():
        y = (torch.from_numpy(i.copy() if not i.flags.writeable else i) @ torch.from_numpy(t.copy() if not t.flags.writeable else t).T).numpy()
    if not np.isfinite(y).all():
        raise ValueError('nonfinite projection')
    return y


def anchored_basis(f):
    f = matrix(f)
    n, m = f.shape
    if min(n,m)<2:
        raise ValueError('need at least two rows and bases')
    a = np.ones(m)/np.sqrt(m)
    v = np.eye(m)[:,0]-a
    q = (np.eye(m)-2*np.outer(v,v)/(v@v))[:,1:]
    g = f@q
    _, u = np.linalg.eigh(g.T@g/n)
    return np.column_stack([a,q@u[:,::-1]])


def choose_basis(f, threshold=.97, rank=None, method='anchor'):
    f = matrix(f)
    if method not in ('anchor','pca') or not np.isfinite(threshold) or not 0<threshold<=1:
        raise ValueError('invalid method or threshold')
    p = anchored_basis(f)
    g = f-f.mean(0)
    g -= g.mean(1,keepdims=True)
    e = np.sum((g@p[:,1:])**2,axis=0)
    if not np.isfinite(e.sum()) or e.sum()<=0:
        raise ValueError('no residual energy')
    curve = np.cumsum(e)/e.sum()
    if rank is None:
        k = min(f.shape[1],int(np.searchsorted(curve,threshold))+2)
    else:
        if isinstance(rank,bool) or not isinstance(rank,Integral) or not 2<=rank<=f.shape[1]:
            raise ValueError('invalid rank')
        k = int(rank)
    if method=='pca':
        _,v=np.linalg.eigh(f.T@f/len(f))
        p=v[:,::-1]
    return p[:,:k],curve


def _normalize(y, task, method, m, a, mu):
    y=matrix(y)
    if task=='cluster':
        d=np.linalg.norm(y,axis=1,keepdims=True)
        z=y
    elif task=='fewshot':
        if method=='anchor':
            d=np.linalg.norm(y[:,1:],axis=1,keepdims=True)/np.sqrt(m-1)
            z=y.copy(); z[:,0]-=mu
        else:
            d=np.sqrt(np.maximum(np.sum(y**2,axis=1,keepdims=True)-(y@a[:,None])**2,0)/(m-1))
            z=y-mu*a
    else:
        raise ValueError('unknown task')
    if not np.isfinite(d).all() or np.any(d<=0):
        raise ValueError('invalid row norm or variance')
    z=(z/d).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError('nonfinite normalization')
    return z


@dataclass(frozen=True)
class SynthesisCandidate:
    original_width: int
    method: str
    texts: np.ndarray
    mean_direction: np.ndarray
    few_mean: float
    energy: float
    cluster_spectral: SpectralCalibration | None
    few_spectral: SpectralCalibration | None

    @property
    def rank(self):
        return len(self.texts)

    @classmethod
    def fit(cls, images, texts, *, threshold=.97, rank=None, method='anchor', spectral=True):
        """Fit from unlabeled calibration images and original text embeddings only."""
        if not isinstance(spectral,bool):
            raise ValueError('spectral must be bool')
        f=project(images,texts)
        p,curve=choose_basis(f,threshold,rank,method)
        m,k=p.shape
        t=(p.T@matrix(texts)).astype(np.float32)
        y=project(images,t).astype(float)
        a=p.T@np.ones(m)/np.sqrt(m)
        mu=float(y[:,0].mean() if method=='anchor' else (y@a).mean())
        g=f.astype(float)-f.astype(float).mean(0); g-=g.mean(1,keepdims=True)
        energy=float(np.linalg.norm(g@p)**2/np.linalg.norm(g)**2)
        c=_normalize(y,'cluster',method,m,a,mu)
        s=_normalize(y,'fewshot',method,m,a,mu)
        return cls(m,method,readonly(t),readonly(a),mu,energy,
                   SpectralCalibration.fit(c) if spectral else None,
                   SpectralCalibration.fit(s) if spectral else None)

    def project(self, images):
        return project(images,self.texts)

    def transform_projected(self,y,*,task,calibrated=True):
        y=matrix(y)
        if y.shape[1]!=self.rank:
            raise ValueError('compressed response width mismatch')
        z=_normalize(y,task,self.method,self.original_width,self.mean_direction,self.few_mean)
        op=self.cluster_spectral if task=='cluster' else self.few_spectral
        if calibrated and op is not None:
            z=op.transform(z)
            z=row_unit(z) if task=='cluster' else z.astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError('nonfinite output')
        return z

    def transform(self,images,*,task,calibrated=True):
        return self.transform_projected(self.project(images),task=task,calibrated=calibrated)
