"""Build an offline budget explorer. No raw prompts, IDs, votes, or network requests."""
import csv
import json
from pathlib import Path
import numpy as np
from frontier import Comparison

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/'local/cost_frontier'


def pack(a):
    def segments(line):
        assert np.all(line.start == line.start[0])
        return dict(n=line.n, first=int(line.start[0]),
                    pieces=[[float(x),float(y),int(t[2]),int(t[3])]
                        for x,y,t in zip(line.x[1:],line.y[1:],line.steps)],
                    x=float(line.x[0]),y=float(line.y[0]))
    return dict(c=a.cost.tolist(),f=a.fixed.tolist(),r=segments(a.random),p=segments(a.personal))


def build():
    with (OUT/'models.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    names = [r['arena'] for r in rows]
    with np.load(ROOT/'local/axis_scale/mean_win.npz') as d:
        scores = d['combined'][:,[d['models'].tolist().index(n) for n in names]]
    data = dict(names=names,mu=scores.mean(axis=0).tolist())
    for mode in ('main','uniform','stress'):
        cost = np.array([float(r[mode]) for r in rows])
        data[mode] = pack(Comparison(cost,scores))
    page = (HERE/'template.html').read_text(encoding='utf8')
    assert page.count('__DATA__') == 1
    (OUT/'explore.html').write_text(page.replace('__DATA__',
        json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')),encoding='utf8')


if __name__ == '__main__':
    build()
