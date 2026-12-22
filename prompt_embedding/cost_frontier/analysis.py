"""Reproduce all three budget frontiers and export selected policies locally."""
import json
import numpy as np
from inputs import load, OUT, write_table
from frontier import Comparison


def evaluate(names, scores, cost, dev, scenario):
    a = Comparison(cost, scores)
    p, r, mu = a.personal, a.random, a.mu
    at_target = float(np.interp(mu.max(), p.y, p.x))
    budgets = np.unique(np.r_[[.1,.15,.2,.25,.5,.75,1,1.5,2,2.5,3,4,5,6,7,8,10,12,15,16,20,30],
                           a.peak, at_target, cost[a.fixed], p.x[-1]])
    table, policies = [], []
    for b in budgets[budgets >= min(cost)]:
        mix, policy = a.policies(b)
        j = a.fixed_at(b)
        shares = policy.mean(axis=0)
        s, t = r.value(b), p.value(b)
        # Count only ballots for the same prompt directly comparing two distinct picks.
        hits, opportunities, other = 0, 0, 0
        index = {n: j for j, n in enumerate(names)}
        for i, l, h, _ in dev:
            if l in index and h in index:
                u, v = index[l], index[h]
                if ((j == u and policy[i, v] > 0) or (j == v and policy[i, u] > 0)):
                    hits += 1
                support = policy[i, v]*mix[0,u] + policy[i, u]*mix[0,v]
                opportunities += int(support > 0)
                other += support
        table.append(dict(budget=b, fixed_model=names[j], fixed_spend=cost[j], fixed_win=mu[j],
            randomized_spend=mix[0] @ cost, randomized_win=s, personalized_spend=shares @ cost,
            personalized_win=t, vs_randomized_pp=100*(t-s), vs_fixed_pp=100*(t-mu[j]),
            same_shares_shuffled_win=shares @ mu, direct_vs_fixed_votes=hits,
            any_support_vs_mix_votes=opportunities, expected_matches_vs_mix=other))
        for method, w in [('randomized', mix[0]), ('personalized', shares)]:
            for k in np.argsort(-w):
                if w[k] > 0:
                    policies.append(dict(budget=b, method=method, model=names[k],
                        fraction=w[k], spend=w[k]*cost[k]))
    write_table(scenario+'_budgets', table)
    write_table(scenario+'_mix', policies)
    write_table(scenario+'_knots', [dict(budget=b, fixed_win=mu[j], randomized_win=q,
        personalized_win=v, vs_randomized_pp=100*(v-q))
        for b, j, q, v in zip(a.knots, a.fixed_at(a.knots), r.value(a.knots), p.value(a.knots))])
    return dict(peak_budget=a.peak, peak_pp=a.gap(a.peak)*100, fixed_best=names[mu.argmax()],
        fixed_target=mu.max(), fixed_budget=r.x[-1], personal_target_budget=at_target,
        saving=1-at_target/r.x[-1], saturation_budget=p.x[-1], saturation_win=p.y[-1],
        saturation_gain_pp=100*(p.y[-1]-mu.max()), fixed_models=[names[i] for i in a.fixed],
        randomized_models=[names[r.start[0]]] + [names[s[3]] for s in r.steps],
        n_segments=len(p.steps))


if __name__ == '__main__':
    names, scores, costs, dev, info = load()
    result = {'data': info}
    for scenario, cost in costs.items():
        result[scenario] = evaluate(names, scores, cost, dev, scenario)
        print(scenario, json.dumps(result[scenario])[:342])
    (OUT/'results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
