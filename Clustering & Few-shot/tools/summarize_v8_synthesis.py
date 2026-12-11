"""Validate completed per-criterion runs and summarize equal-weight criteria."""
import argparse,csv,json,math
from pathlib import Path
from statistics import mean

METHODS=('anchor','pca','matched_full','matched_white','native_evalmean','native_fitmean')
CRITERIA=('color','shape','texture','count','number','suits')

def summarize(root):
    rows=[]; summary=[]
    for c in CRITERIA:
        d=root/c; meta=json.loads((d/'meta.json').read_text())
        with (d/'runs.csv').open(newline='') as f: rr=list(csv.DictReader(f))
        expected={(m,t,s,h) for m in METHODS for t in ('cluster','fewshot') for s in range(3) for h in ([0] if t=='cluster' else [1,5,10])}
        actual={(r['method'],r['task'],int(r['eval_seed']),int(r['shots'] or 0)) for r in rr}
        if len(rr)!=len(expected) or actual!=expected: raise ValueError(f'{c}: missing or duplicate runs')
        for r in rr:
            if r['criterion']!=c or r['warning'] or (r['task']=='cluster' and int(r['n_found'])!=meta['n_clusters']): raise ValueError(f'{c}: unexpected criterion, warning or cluster count')
            if not math.isfinite(float(r['nmi'] if r['task']=='cluster' else r['acc'])): raise ValueError(f'{c}: nonfinite metric')
            if int(r['k'])!=(meta['rank'] if r['method'] in ('anchor','pca') else int(r['M'])):raise ValueError(f'{c}: rank mismatch')
        if len({r['split_seed'] for r in rr})!=1:raise ValueError('split mismatch')
        for m in METHODS:
            sub=[r for r in rr if r['method']==m]; fs=[r for r in sub if r['task']=='fewshot']; cl=[r for r in sub if r['task']=='cluster']
            summary.append(dict(dataset='cards' if c in ('number','suits') else 'clevr4',criterion=c,method=m,k=int(sub[0]['k']),M=int(sub[0]['M']),nmi=mean(float(r['nmi']) for r in cl),fewshot=mean(float(r['acc']) for r in fs),**{f'shot{h}':mean(float(r['acc']) for r in fs if int(r['shots'])==h) for h in (1,5,10)}))
        rows+=rr
    if len({r['split_seed'] for r in rows})!=1:raise ValueError('split mismatch across criteria')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();s=summarize(a.results)
    with a.out.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(s[0]));w.writeheader();w.writerows(s)
    print(f'Validated {len(s)*12} runs; wrote {len(s)} criterion/method rows.')
