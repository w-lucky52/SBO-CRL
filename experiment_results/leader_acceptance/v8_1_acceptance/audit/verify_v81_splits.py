"""Run from Clustering & Few-shot with the member4 Git archive as the argument."""
import sys, csv, io, json, hashlib, zipfile
from pathlib import Path
from collections import Counter
import numpy as np

def check(ok, what):
    if not ok:
        raise ValueError(what)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def idx(seq):
    return digest(np.asarray(seq,dtype='<i8').tobytes())

def verify(z,ds,c):
    prefix=f'experiment_results/improvement/v8_1/{ds}/{c}/'
    meta=json.loads(z.read(prefix+'meta.json'))
    folder=Path('data')/ds
    check(meta['complete'] and meta['criterion']==c, 'metadata')
    for suffix in ('_image_embedding.npy','_common_texts.npy','_labels.txt'):
        f=folder/(c+suffix)
        check(digest(f.read_bytes())==meta['cache_hashes'][f.name],f'cache mismatch: {f}')
    y=np.loadtxt(folder/(c+'_labels.txt'))
    n=len(y)
    check(n==meta['n_samples'] and n==(8029 if ds=='cards' else 10531),'N')
    classes=np.unique(y)
    check(len(classes)==meta['n_clusters'],'number of classes')
    all_h=idx(np.arange(n))
    expected={}
    for seed in range(20):
        for shot in [1,5,10]:
            rng=np.random.RandomState(seed)
            tr=[]; te=[]
            for label in classes:
                a=np.flatnonzero(y==label)
                rng.shuffle(a)
                tr.extend(a[:shot]); te.extend(a[shot:])
            check(len(tr)==shot*len(classes) and np.array_equal(np.sort(tr+te),np.arange(n)),'partition')
            expected[seed,shot]=(len(tr),idx(tr),len(te),idx(te))
    rows=list(csv.DictReader(io.StringIO(z.read(prefix+'runs.csv').decode('utf-8-sig'),newline='')))
    check(len(rows)==4060,'row count')
    seen=set();counts=Counter()
    for r in rows:
        check(r['criterion']==c and r['dataset']==ds and r['status']=='ok','unexpected row')
        seed=int(r['eval_seed']);shot=int(r['shots'] or 0)
        mode=r['mode'];m=r['method'];key=(mode,seed,shot,m,r['selection_seed'])
        check(key not in seen and 0<=seed<20,'duplicate or bad seed')
        seen.add(key);counts[mode,seed,shot]+=1
        if r['task']=='cluster':
            check(mode=='fullpool' and shot==0,'cluster scope')
            ref=(0,'',n,all_h)
        else:
            check(r['task']=='fewshot' and mode in ('transductive','inductive'),'fewshot scope')
            ref=expected[seed,shot]
        check((int(r['n_train']),r['train_hash'],int(r['n_test']),r['test_hash'])==ref,f'split mismatch: {key}')
        fit=(0,'') if m=='clip' or (m=='crl' and not shot) else (ref[:2] if mode=='inductive' else (n,all_h))
        check((int(r['n_fit']),r['fit_hash'])==fit,f'fit scope mismatch: {key}')
    check(len(counts)==140 and set(counts.values())=={29},'missing combinations')
    print(f'{ds}/{c}: PASS  N={n}, caches=3, splits=60, rows=4060')

if __name__=='__main__':
    if len(sys.argv)!=2:
        sys.exit('Usage: python verify_v81_splits.py member4_v81_experiments.zip')
    failures=[]
    with zipfile.ZipFile(sys.argv[1]) as z:
        print('Git archive:',z.comment.decode(errors='replace'))
        for c in ['color','shape','texture','count','number','suits']:
            try:
                verify(z,'cards' if c in ('number','suits') else 'clevr4',c)
            except Exception as ex:
                print(c,'FAIL',ex); failures.append(c)
    if failures:
        sys.exit('Check: '+','.join(failures))
    print('PASS: 18 cache files, 360 splits, 24360 rows. Does not refit models.')
