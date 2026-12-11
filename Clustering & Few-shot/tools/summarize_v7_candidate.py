"""Summarize complete frozen Cards validation. No test-set parameter selection."""
import argparse,csv,json,math,statistics
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.results);out=Path(a.out)
 if out.exists(): raise SystemExit('refusing existing summary directory')
 records=[];paired=[];counts={};failures=[]
 for crit,K in [('number',13),('suits',4)]:
  folder=root/crit;meta=json.loads((folder/'meta.json').read_text());
  expected=dict(scope='frozen V7 validation',split_seed=20261210,retention=.5,alpha=.25,ridge_ratio=.1,n_init=10,random_seeds=list(range(7000,7008)),eval_seeds=list(range(5)),shots=[1,5,10])
  if any(meta.get(k)!=v for k,v in expected.items()) or not meta.get('provenance','').strip(): raise ValueError(f'{crit}: invalid frozen protocol or missing provenance')
  if len(meta['class_counts'])!=K or min(meta['class_counts'])<=10: raise ValueError(f'{crit}: class coverage mismatch')
  with (folder/'runs.csv').open(newline='') as f: rows=list(csv.DictReader(f))
  def key(r):return (r['method'],int(r['selection_seed']),r['task'],r['transform'],int(r['eval_seed']),int(r['shots']) if r.get('shots') else None)
  actual={key(r):r for r in rows};want=set()
  for m,s in [('full',-1),('raw',-1)]+[('random',i) for i in range(7000,7008)]:
   for es in range(5):
    for t in ['baseline','partial']:
     want.add((m,s,'cluster',t,es,None))
     for h in [1,5,10]: want.add((m,s,'fewshot',t,es,h))
    if m=='full':
     for h in [1,5,10]:want.add((m,s,'fewshot','full_original',es,h))
  if len(rows)!=415 or len(actual)!=415 or set(actual)!=want or any(r['criterion']!=crit for r in rows): raise ValueError(f'{crit}: missing, duplicate, or unexpected records')
  for r in rows:
   metrics=['nmi','acc','ari','fm'] if r['task']=='cluster' else ['acc']
   if any(not math.isfinite(float(r[m])) for m in metrics): raise ValueError(f'{crit}: nonfinite metrics')
   if r.get('warning') or (r['task']=='cluster' and int(r['n_found'])!=K): failures.append(dict(criterion=crit,key=list(key(r)),warning=r.get('warning',''),n_found=r.get('n_found','')))
  for task,metric,h in [('cluster',m,None) for m in ['nmi','acc','ari','fm']]+[('fewshot','acc',h) for h in [1,5,10,'mean']]:
   def value(method,t,ss=-1):
    hs=[1,5,10] if h=='mean' else [h]
    return statistics.mean(float(actual[method,ss,task,t,es,hh][metric]) for es in range(5) for hh in hs)
   b=value('full','baseline');fp=value('full','partial');raw_b=value('raw','baseline');raw=value('raw','partial');rr=[value('random','partial',ss) for ss in range(7000,7008)];random=statistics.mean(rr)
   row=dict(criterion=crit,task=task,metric=metric,shots=h,full_baseline=b,full_partial=fp,raw_baseline=raw_b,raw_partial=raw,random_partial=random,full_partial_vs_full=fp-b,raw_vs_full=raw-b,raw_vs_random=raw-random,raw_vs_full_partial=raw-fp,raw_partial_vs_raw=raw-raw_b,random_wins=sum(raw>r for r in rr))
   if task=='fewshot':row['full_original']=value('full','full_original');row['raw_vs_full_original']=raw-row['full_original']
   records.append(row)
   for ss,v in zip(range(7000,7008),rr):paired.append(dict(criterion=crit,task=task,metric=metric,shots=h,selection_seed=ss,random_partial=v,raw_partial=raw,delta=raw-v))
  counts[crit]=len(rows)
 primary=[r for r in records if (r['task']=='cluster' and r['metric']=='nmi') or r['shots']=='mean']
 gates={}
 for name in ['raw_vs_full','raw_vs_random']:
  by={t:[r[name] for r in primary if r['task']==t] for t in ['cluster','fewshot']}
  gates[name]=dict(means={t:statistics.mean(v) for t,v in by.items()},passed=all(min(v)>=0 and statistics.mean(v)>=.5 for v in by.values()) and not failures)
 out.mkdir(parents=True,exist_ok=False)
 for file,data in [('contrasts.csv',records),('random_distribution.csv',paired)]:
  with (out/file).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
 (out/'validation.json').write_text(json.dumps(dict(records=counts,gates=gates,warnings_or_degenerate=failures,scope='descriptive; independence depends on data provenance; no statistical significance claim'),indent=2))
 print(json.dumps(gates,indent=2))
if __name__=='__main__':main()
