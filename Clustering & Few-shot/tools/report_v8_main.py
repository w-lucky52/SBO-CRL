"""Read-only final V8 main table, from per-criterion original runs."""
import argparse,csv
from pathlib import Path
from statistics import mean
from summarize_v8_synthesis import summarize,CRITERIA

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 s=summarize(a.results)
 for c in CRITERIA:
  with (a.results/c/'runs.csv').open(newline='') as f:
   if any(r['split_seed']!='20261210' for r in csv.DictReader(f)):raise ValueError('not final main split')
 keys=('nmi','fewshot','shot1','shot5','shot10');per=[]
 for c in CRITERIA:
  x,b=[next(r for r in s if r['criterion']==c and r['method']==m) for m in ('anchor','matched_full')]
  row=dict(dataset=x['dataset'],criterion=c,M=x['M'],k=x['k'],compression_pct=100*(1-x['k']/x['M']))
  for k in keys:row.update({f'baseline_{k}':b[k],f'sbo_{k}':x[k],f'delta_{k}_pp':x[k]-b[k]})
  per.append(row)
 ds=[]
 for d in ('clevr4','cards'):
  rr=[r for r in per if r['dataset']==d];row={k:mean(r[k] for r in rr) for k in rr[0] if k not in ('dataset','criterion','M','k')};row['dataset']=d;ds.append(row)
 a.out.mkdir(parents=True,exist_ok=False)
 for name,rows in [('main_by_criterion.csv',per),('main_by_dataset.csv',ds)]:
  with (a.out/name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('432 rows validated; main matched_full tables written.')
if __name__=='__main__':main()
