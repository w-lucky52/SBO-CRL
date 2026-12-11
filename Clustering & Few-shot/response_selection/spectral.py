"""Frozen V6.11 response-space calibration. No labels accepted by fit."""
from dataclasses import dataclass
import numpy as np

def matrix(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or min(a.shape)<1 or not np.isfinite(a).all():
        raise ValueError('expected nonempty finite 2D matrix')
    return a

@dataclass(frozen=True)
class SpectralCalibration:
    mean: np.ndarray
    operator: np.ndarray
    alpha: float
    ridge: float

    @classmethod
    def fit(cls,x,*,alpha=.25,ridge_ratio=.1):
        x=matrix(x)
        if len(x)<2 or not np.isfinite(alpha) or not 0<=alpha<=.5 or not np.isfinite(ridge_ratio) or ridge_ratio<=0:
            raise ValueError('invalid fit parameters')
        mu=x.mean(0); z=x-mu
        vals,u=np.linalg.eigh(z.T@z/len(z)); vals=np.maximum(vals,0)
        ridge=float(ridge_ratio*vals.mean())
        if not np.isfinite(ridge) or ridge<=0: raise ValueError('zero or invalid calibration variance')
        op=(u*(vals+ridge)**(-alpha))@u.T if alpha else np.eye(x.shape[1])
        if not np.isfinite(op).all(): raise ValueError('invalid operator')
        mu.setflags(write=False); op.setflags(write=False)
        return cls(mu,op,float(alpha),ridge)

    def transform(self,x):
        x=matrix(x)
        if x.shape[1]!=len(self.mean): raise ValueError('dimension mismatch')
        z=(x-self.mean)@self.operator
        if not np.isfinite(z).all(): raise ValueError('invalid output')
        return z
