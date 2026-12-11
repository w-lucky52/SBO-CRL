"""Single-thread cached-feature timing, not whole official CRL runtime."""
import argparse,csv,json,sys,time,platform
from pathlib import Path
import numpy as np,torch,sklearn
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--clevr',required=True);p.add_argument('--cards',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
root=Path(a.repo)/'Clustering & Few-shot';sys.path[:0]=[str(root),str(root/'tools')]
from response_selection import calibration_split,load_dataset,cache_hashes,index_sha256
from response_selection.spectral import SpectralCalibration
from response_selection.synthesis import SynthesisCandidate
rows=[];meta={};torch.set_num_threads(1);torch.set_num_interop_threads(1)

with threadpool_limits(limits=1),torch.inference_mode():
 for c in ['color','shape','texture','count','number','suits']:
  data=a.cards if c in ['number','suits'] else a.clevr;img,txt,lab,_=load_dataset(data,c);ci,ei,_=calibration_split(len(img),seed=20261210,fraction=.2);I=torch.from_numpy(np.asarray(img,dtype=np.float32)).contiguous();T=torch.from_numpy(np.asarray(txt,dtype=np.float32)).contiguous();C=I[ci].contiguous();E=I[ei].contiguous();M=len(T);R=C@T.T;model=SynthesisCandidate.fit(C.numpy(),T.numpy());k=model.rank
  meta[c]={'cache_hashes':cache_hashes(data,c),'fit_hash':index_sha256(ci),'eval_hash':index_sha256(ei)}
  fitmean=R.mean()
  for n in [1,256,len(ei)]:
   X=E[:n]
   for task in ['projection','cluster','fewshot']:
    def native(fixed=False):
     Y=X@T.T
     if task=='cluster':Y/=torch.norm(Y,p=2,dim=1,keepdim=True)
     elif task=='fewshot':Y=Y-(fitmean if fixed else Y.mean());Y/=torch.std(Y,dim=1,keepdim=True)
     return Y.numpy()
    def compact():
     return model.project(X.numpy()) if task=='projection' else model.transform(X.numpy(),task=task)
    funcs={'native_batch':native,'native_fitmean':lambda:native(True),'anchor_api':compact}
    for f in funcs.values():
     z=f();assert np.isfinite(z).all()
     for _ in range(2):f()
    keys=list(funcs)
    for i in range(7):
     for method in keys[i%3:]+keys[:i%3]:
      t=time.perf_counter_ns();funcs[method]();ms=(time.perf_counter_ns()-t)/1e6
      rows.append(dict(criterion=c,M=M,k=k,batch=n,task=task,method=method,repeat=i,ms=ms))
  print(c,'done',flush=True)
  with (out/'timings.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'meta.json').write_text(json.dumps({'conditions':meta,'versions':{'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__,'platform':platform.platform()},'protocol':{'seed':20261210,'fraction':.2,'tau':.97,'threads':1,'repeats':7,'warmups':3,'batch_sizes':[1,256,'all']}},indent=2))
