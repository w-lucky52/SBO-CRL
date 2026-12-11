"""V8 frozen cached-feature evaluator. One criterion per invocation; no overwrite."""
import argparse,csv,json,sys,warnings,platform
from pathlib import Path
import numpy as np
import torch,sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from response_selection import calibration_split,map_labels,load_dataset,cache_hashes,index_sha256
from response_selection.synthesis import SynthesisCandidate
from response_selection.candidate import ResponseCandidate
from run_selection_eval import build_representation,evaluate_clustering,few_shot_split,linear_probe,normalize_for_clustering,normalize_for_fewshot

def run(a):
    dest=Path(a.out)/a.criterion
    dest.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        hashes=cache_hashes(a.data_dir,a.criterion)
        img,txt,lab,_=load_dataset(a.data_dir,a.criterion)
        y,_=map_labels(np.asarray(lab)); ci,ei,_=calibration_split(len(y),seed=a.split,fraction=.2)
        R=build_representation(img,txt); f=R[ci]; x=R[ei]; M=len(txt); K=len(np.unique(y[ei]))
        models={m:SynthesisCandidate.fit(img[ci],txt,method=m) for m in ['anchor','pca']}
        assert models['anchor'].rank==models['pca'].rank
        match=ResponseCandidate.fit(f.numpy(),selector='off',compensation=True,spectral=True,texts=txt)
        rows=[]
        for method in ['anchor','pca','matched_full','matched_white','native_evalmean','native_fitmean']:
            for task in ['cluster','fewshot']:
                if method in models:
                    H=models[method].transform(img[ei],task=task); k=models[method].rank
                elif method.startswith('matched'):
                    H=match.transform(x.numpy(),task=task,calibrated=method=='matched_white'); k=M
                else:
                    if task=='cluster':H=normalize_for_clustering(x).numpy()
                    elif method=='native_evalmean':H=normalize_for_fewshot(x).numpy()
                    else:H=((x-f.mean())/torch.std(x,dim=1,keepdim=True)).numpy()
                    k=M
                for es in range(3):
                    base=dict(criterion=a.criterion,method=method,task=task,split_seed=a.split,eval_seed=es,k=k,M=M)
                    if task=='cluster':
                        with warnings.catch_warnings(record=True) as ws:
                            warnings.simplefilter('always'); km=KMeans(n_clusters=K,n_init=10,random_state=es).fit(H)
                        rows.append(dict(**base,n_found=len(np.unique(km.labels_)),**evaluate_clustering(y[ei],km.labels_,K),warning='; '.join(str(w.message) for w in ws)))
                    else:
                        for h in (1,5,10):
                            tr,te=few_shot_split(y[ei],es,h)
                            with warnings.catch_warnings(record=True) as ws:
                                warnings.simplefilter('always'); acc=100*linear_probe(H[tr],y[ei][tr],H[te],y[ei][te])
                            rows.append(dict(**base,shots=h,acc=acc,warning='; '.join(str(w.message) for w in ws)))
            print(a.criterion,method,'done',flush=True)
        assert len(rows)==72 and hashes==cache_hashes(a.data_dir,a.criterion)
        with (dest/'runs.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(key for r in rows for key in r)));w.writeheader();w.writerows(rows)
        (dest/'meta.json').write_text(json.dumps(dict(cache_hashes=hashes,fit_hash=index_sha256(ci),eval_hash=index_sha256(ei),python=sys.version,numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,platform=platform.platform(),rank=models['anchor'].rank,energy={m:v.energy for m,v in models.items()},n_clusters=K),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--criterion',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--split',type=int,default=20261210);run(p.parse_args())
