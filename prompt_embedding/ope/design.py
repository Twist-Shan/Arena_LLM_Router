"""Collect train-only dates, prices, prompt keys and assignment variables, without using outcomes."""
from pathlib import Path
import csv,json,sys
import numpy as np
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from prepare import DEFAULT
OUT=ROOT/'local'/'ope'
OUT.mkdir(exist_ok=True,parents=True)

def prices():
    with (ROOT/'cost_frontier/prices.csv').open(encoding='utf8') as f:
        return {v['arena']:[float(v['usd_in_per_million']),float(v['usd_out_per_million'])] for v in csv.DictReader(f)}

def collect():
    names=json.loads((ROOT/'local/logloss_pilot/model_index.json').read_text())['models']
    votes={}
    with (ROOT/'local/private/votes.jsonl').open(encoding='utf8') as f:
        for line in f:
            if '"train"' not in line:continue
            r=json.loads(line)
            if r['split']=='train':
                votes[r['battle']]=[r['id'],names.index(r['a']),names.index(r['b'])]
    columns=['id','model_a','model_b','timestamp','language']+['conv_metadata.'+k for k in
              ('sum_user_tokens','sum_assistant_a_tokens','sum_assistant_b_tokens')]
    for path in sorted((DEFAULT/'data').glob('train-*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(columns=columns):
            for r in batch.to_pylist():
                if r['id'] not in votes:continue
                v=votes[r['id']]
                assert [names[v[1]],names[v[2]]]==[r['model_a'],r['model_b']]
                m=r['conv_metadata']
                v.extend([r['timestamp'].date().isoformat(),r['language'],m['sum_user_tokens'],
                          m['sum_assistant_a_tokens'],m['sum_assistant_b_tokens']])
    ids,a,b,t,lang,ti,ta,tb=map(np.asarray,zip(*votes.values()))
    assert len(ids)==31456 and len(set(ids))==29951
    np.savez_compressed(OUT/'design.npz',names=names,ids=ids,a=a,b=b,t=t,lang=lang,ti=ti,ta=ta,tb=tb)

def show():
    p=prices()
    with np.load(OUT/'design.npz') as d:
        names=d['names']
        a,b=d['a'],d['b']
        t=d['t'].astype('datetime64[D]')
        w=(t-t.min()).astype(int)//7
        print(t.min(),t.max(),np.bincount(w),np.unique(d['lang'],return_counts=True))
        for j,n in enumerate(names):
            if n in p:
                u=(a==j)|(b==j)
                print(j,n[:25].ljust(25),' '.join('%3d'%k for k in np.bincount(w[u],minlength=w.max()+1)))

if __name__=='__main__':
    collect()
    show()
