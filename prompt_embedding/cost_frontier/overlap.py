"""What information do the Arena logs contain about a frozen many-way policy?

Does not read test labels, fit a policy to dev outcomes or estimate a causal lift.
All output files contain only aggregate summaries.
"""
import csv
from collections import Counter, defaultdict
import json
from math import comb
import numpy as np
import pyarrow.parquet as pq
from inputs import DEFAULT, ROOT, OUT, write_table
from frontier import Comparison

BUDGETS = (1, 5, 10)
N_PERM = 20000
SEED = 4193


def setup():
    with (OUT/'models.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    names = [r['arena'] for r in rows]
    with np.load(ROOT/'local/axis_scale/mean_win.npz') as data:
        roster = data['models'].astype(str).tolist()
        idx = {k:i for i,k in enumerate(data['prompts'].astype(str))}
        scores = data['combined'][:,[roster.index(n) for n in names]]
    comparison = Comparison(np.array([float(r['main']) for r in rows]), scores)
    records = {}
    with (ROOT/'local/private/votes.jsonl').open(encoding='utf8') as f:
        for line in f:
            if '"dev"' not in line and '"train"' not in line:
                continue
            v = json.loads(line)
            if v['split'] in ('train','dev'):
                assert v['battle'] not in records
                records[v['battle']] = v
    for path in sorted((DEFAULT/'data').glob('train-*.parquet')):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=['id','timestamp']):
            for key, stamp in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                if key in records:
                    records[key]['day'] = stamp.date()
    pairs = Counter()
    dates = defaultdict(set)
    dev, first = [], {}
    for v in records.values():
        x,z = v['a'], v['b']
        a,b = sorted((x,z))
        t = v['day']
        pairs[a,b] += 1
        dates[a].add(t)
        dates[b].add(t)
        if v['split']=='dev':
            i = idx[v['id']]
            ticket = (i, a, b, t, v['y'] if x==a else 1-v['y'])
            dev.append(ticket)
            first.setdefault(i,ticket)
        else:
            assert v['id'] not in idx
    assert len(records)==35264 and len(dev)==3808 and len(first)==3610
    spans = {k:(min(ds),max(ds)) for k,ds in dates.items()}
    return names, comparison, dev, list(first.values()), spans, pairs


def prop(w,i,a,lookup):
    return w[i,lookup[a]] if a in lookup else 0.


def support(budget, names, dev, spans, mix, route):
    lookup = {n:j for j,n in enumerate(names)}
    q = mix[0]
    baseline = np.broadcast_to(q,route.shape)
    r = Counter()
    for i,a,b,t,_ in dev:
        r['n'] += 1
        u,v = prop(route,i,a,lookup), prop(route,i,b,lookup)
        x,z = prop(baseline,i,a,lookup), prop(baseline,i,b,lookup)
        r['route_in_pair'] += int(u+v>0)
        r['random_support_in_pair'] += int(x+z>0)
        r['both_selections_possible'] += int(u*z+v*x>0)
        r['expected_both_distinct'] += u*z+v*x
        r['expected_route_in_pair'] += u+v
        r['expected_random_in_pair'] += x+z
        in_span = np.array([int(spans[n][0]<=t<=spans[n][1]) for n in names])
        r['outside_recorded_span_route'] += route[i]@(1-in_span)
        r['outside_recorded_span_random'] += q@(1-in_span)
    return dict(budget=budget, **r)


def block_pmf(a,b,y):
    """Conditional distribution of matches won under all within-block permutations."""
    assert np.all((a==0)|(a==1)) and np.all((b==0)|(b==1)) and np.all(a+b<=1)
    na, nb, nw = int(a.sum()), int(b.sum()), int(y.sum())
    other = len(y)-na-nb
    pmf = np.zeros(na+nb+1)
    for u in range(na+1):
        for v in range(nb+1):
            if 0 <= nw-u-v <= other:
                pmf[u+nb-v] += comb(na,u)*comb(nb,v)*comb(other,nw-u-v)/comb(len(y),nw)
    assert np.isclose(pmf.sum(),1.)
    return pmf


def check(budget,names,first,route,strata):
    """Shuffle policy assignments in the same model pair and time block.

    The observed matchup is fixed. A randomized reassignment has exactly the
    same number of matched picks in each group as the original policy.
    """
    lookup = {n:j for j,n in enumerate(names)}
    groups = defaultdict(list)
    for i,a,b,t,y in first:
        period = {'month':t.strftime('%Y-%m'), 'week':t.isocalendar()[:2], 'all':None}[strata]
        groups[a,b,period].append((prop(route,i,a,lookup),prop(route,i,b,lookup),y))
    rng = np.random.default_rng(SEED)
    observed, expected, mass, support_n, blocks = 0.,0.,0.,0,0
    sims = np.zeros(N_PERM)
    pmf = np.ones(1)
    for group in groups.values():
        if len(group)<2:
            continue
        a,b,y = np.asarray(group).T
        diff = a-b
        if np.ptp(diff) < 1e-12:
            continue
        # Only blocks whose choice can change the score under permutation.
        blocks += 1
        mass += (a+b).sum()
        support_n += int(np.sum((a+b)>0))
        observed += np.dot(diff,y)+b.sum()
        pmf = np.convolve(pmf,block_pmf(a,b,y))
        expected += diff.sum()*y.mean()+b.sum()
        n_win = int(y.sum())
        if n_win in (0,len(y)):
            sims += diff.sum()*y.mean()+b.sum()
        else:
            # A random assignment is equivalent to selecting a uniform subset
            # of positions for the fixed number of A wins.
            pick = np.argpartition(rng.random((N_PERM,len(y))),n_win-1,axis=1)[:,:n_win]
            sims += diff[pick].sum(axis=1)+b.sum()
    assert abs(sims.mean() - expected) < 6*sims.std()/np.sqrt(N_PERM) + 1e-10
    diff = (observed-expected)/mass
    null = (sims-expected)/mass
    lo,hi = np.quantile(null,[.025,.975])
    pvalue = (1+np.count_nonzero(np.abs(null)>=abs(diff)-1e-11))/(1+N_PERM)
    grid = np.arange(len(pmf))
    assert np.isclose(grid@pmf, expected) and np.isclose(pmf.sum(),1.)
    exact = pmf[np.abs(grid-expected)>=abs(observed-expected)-1e-11].sum()
    assert abs(exact-pvalue)<.02
    return dict(budget=budget, block=strata, blocks=blocks, matched_prompts=support_n,
        matched_mass=mass, wins=observed, win_rate=observed/mass, shuffled_win_rate=expected/mass,
        residual_pp=diff*100, null_low_pp=lo*100, null_high_pp=hi*100, permutation_p=exact, simulated_p=pvalue,
        permutations=N_PERM,seed=SEED)


if __name__ == '__main__':
    names, a, dev, first, spans, pairs = setup()
    summary = dict(n_models=len(spans), n_pairs_observed=len(pairs),
        n_pairs_possible=len(spans)*(len(spans)-1)//2, n_train_dev=sum(pairs.values()),
        n_dev=len(dev), n_first=len(first),
        spans={n:[str(x),str(z)] for n,(x,z) in spans.items()})
    all_support, checks = [], []
    for budget in BUDGETS:
        r,p = a.policies(budget)
        row = support(budget,names,dev,spans,r,p)
        all_support.append(row)
        print(budget,'single',row['route_in_pair'],'joint',row['both_selections_possible'],
              'outside',row['outside_recorded_span_route'])
        for block in ('month','all','week'):
            t = check(budget,names,first,p,block)
            checks.append(t)
            print(block,t['matched_prompts'],*[round(t[k],4) for k in
                ('win_rate','shuffled_win_rate','residual_pp','permutation_p')])
    pair = tuple(sorted(names[j] for j in np.flatnonzero(a.policies(5)[0][0])))
    assert len(pair)==2
    summary.update(mix_at_5=pair, mix_train_dev=pairs[pair],
                   mix_dev=sum((x,z)==pair for i,x,z,t,y in dev))
    write_table('overlap',all_support)
    write_table('within_pair',checks)
    (OUT/'coverage.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
