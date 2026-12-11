"""Frozen V7 validation runner; separate output per condition, no silent reuse."""
import argparse,csv,json,sys,platform,warnings,hashlib
from pathlib import Path
import numpy as np,torch,sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from response_selection import calibration_split,map_labels,load_dataset,index_sha256,cache_hashes
from response_selection.candidate import ResponseCandidate
from run_selection_eval import build_representation,normalize_for_fewshot,evaluate_clustering,few_shot_split,linear_probe

SEED=20261210
EXPECTED={'color':10,'shape':10,'texture':10,'count':10,'number':13,'suits':4}

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--criterion',required=True,choices=EXPECTED);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true',help='Reduced regression only, not independent validation');p.add_argument('--provenance',default='',help='Feature model and extraction revision');a=p.parse_args()
 if a.criterion in ('number','suits') and not a.smoke and not a.provenance.strip(): p.error('Cards requires cache provenance')
 data=Path(a.data_dir);crit=a.criterion;dest=Path(a.out)/crit
 if dest.exists(): raise SystemExit(f'refusing existing output {dest}')
 with threadpool_limits(limits=1):
  torch.set_num_threads(1)
  before=cache_hashes(str(data),crit);img,txt,lab,_=load_dataset(str(data),crit)
  raw_labels=np.loadtxt(data/f"{crit}_labels.txt")
  if raw_labels.ndim!=1 or not np.isfinite(raw_labels).all() or not np.array_equal(raw_labels,lab): raise ValueError("invalid or noninteger labels")
  if not np.isfinite(img).all() or not np.isfinite(txt).all(): raise ValueError('nonfinite cache')
  y,_=map_labels(np.asarray(lab));ci,ei,_=calibration_split(len(y),seed=SEED,fraction=.2)
  K=EXPECTED[crit];classes,counts=np.unique(y[ei],return_counts=True)
  if len(np.unique(y))!=K or len(classes)!=K or counts.min()<=10: raise ValueError(f'expected {K} classes and >10 held-out samples per class, found {counts.tolist()}')
  if np.intersect1d(ci,ei).size: raise ValueError('overlapping split')
  R=build_representation(img,txt).numpy().astype(float);M=R.shape[1];F=R[ci];X=R[ei]
  randoms=[7000] if a.smoke else list(range(7000,7008));seeds=[0] if a.smoke else list(range(5));shots=[1,5,10]
  fs={(es,h):few_shot_split(y[ei],es,h) for es in seeds for h in shots};rows=[];cfg=[]
  for method,selector,ss in [('full','off',-1),('raw','response',-1)]+[('random','random',s) for s in randoms]:
   m=ResponseCandidate.fit(F,selector=selector,texts=txt,selection_seed=ss)
   cfg.append(dict(method=method,selection_seed=ss,indices=m.indices.tolist(),counts=m.counts.tolist(),weights=m.weights.tolist()))
   base=dict(criterion=crit,split_seed=SEED,method=method,selection_seed=ss,k=len(m.indices),M=M)
   for t,calibrated in [('baseline',False),('partial',True)]:
    H=m.transform(X,task='cluster',calibrated=calibrated)
    for es in seeds:
     with warnings.catch_warnings(record=True) as ws:
      warnings.simplefilter('always');km=KMeans(n_clusters=K,n_init=10,random_state=es).fit(H)
     rows.append(dict(**base,task='cluster',transform=t,eval_seed=es,n_found=len(np.unique(km.labels_)),**evaluate_clustering(y[ei],km.labels_,K),warning='; '.join(str(v.message) for v in ws)))
    H=m.transform(X,task='fewshot',calibrated=calibrated)
    for (es,h),(tr,te) in fs.items():
     if len(tr)!=K*h or np.intersect1d(tr,te).size: raise ValueError('invalid few-shot episode')
     with warnings.catch_warnings(record=True) as ws:
      warnings.simplefilter('always');acc=100*linear_probe(H[tr],y[ei][tr],H[te],y[ei][te])
     rows.append(dict(**base,task='fewshot',transform=t,eval_seed=es,shots=h,acc=acc,warning='; '.join(str(v.message) for v in ws)))
   if method=='full':
    H=normalize_for_fewshot(torch.from_numpy(X[:,m.indices].astype(np.float32))).numpy()
    for (es,h),(tr,te) in fs.items():
     with warnings.catch_warnings(record=True) as ws:
      warnings.simplefilter('always');acc=100*linear_probe(H[tr],y[ei][tr],H[te],y[ei][te])
     rows.append(dict(**base,task='fewshot',transform='full_original',eval_seed=es,shots=h,acc=acc,warning='; '.join(str(v.message) for v in ws)))
   print(crit,method,ss,'done',flush=True)
  keys=[(r['method'],r['selection_seed'],r['task'],r['transform'],r['eval_seed'],r.get('shots')) for r in rows]
  if len(keys)!=len(set(keys)) or len(rows)!=(27 if a.smoke else 415): raise ValueError('unexpected evaluation count')
  if before!=cache_hashes(str(data),crit): raise ValueError('cache changed during evaluation')
  dest.mkdir(parents=True,exist_ok=False)
  with (dest/'runs.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
  (dest/'configs.json').write_text(json.dumps(cfg,indent=2))
  (dest/'meta.json').write_text(json.dumps(dict(scope='smoke only' if a.smoke else 'frozen V7 validation',provenance=a.provenance,cache_hashes=before,fit_hash=index_sha256(ci),eval_hash=index_sha256(ei),n_fit=len(ci),n_eval=len(ei),class_counts=counts.tolist(),split_seed=SEED,retention=.5,alpha=.25,ridge_ratio=.1,n_init=10,random_seeds=randoms,eval_seeds=seeds,shots=shots,python=sys.version,platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,source_hashes={str(q.relative_to(Path(__file__).resolve().parents[1])):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__).resolve(),Path(__file__).resolve().parents[1]/'response_selection'/'candidate.py',Path(__file__).resolve().parents[1]/'response_selection'/'spectral.py']}),indent=2))
  print('complete',len(rows),flush=True)

if __name__=='__main__': main()
