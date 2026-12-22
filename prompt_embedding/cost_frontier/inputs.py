"""Read the frozen development predictions and aggregate training token counts."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from prepare import DEFAULT

OUT = ROOT / 'local' / 'cost_frontier'
SOURCE = 'https://raw.githubusercontent.com/badlogic/pi-mono/v0.18.0/packages/ai/src/models.generated.ts'
SHA = '857295c787d2a238f03f04cdf4bc76f1dcb7e3d49ad78fcd6b0a51b473d5660c'


def write_table(name, rows):
    with (OUT / (name + '.csv')).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_prices(rows):
    # The small pinned CSV is sufficient for offline reproduction.
    src = OUT / 'pi.ts'
    if not src.exists():
        return
    assert hashlib.sha256(src.read_bytes()).hexdigest() == SHA
    catalog = {}
    for block in src.read_text(encoding='utf-8').split('satisfies Model'):
        if 'provider: "openrouter"' in block:
            name = re.search('id: "([^"]+)"', block)[1]
            catalog[name] = [float(v) for v in re.search(
                r'cost: \{\s+input: ([\d.e-]+),\s+output: ([\d.e-]+)', block).groups()]
    for row in rows:
        np.testing.assert_allclose(catalog[row['openrouter']],
            [float(row['usd_in_per_million']), float(row['usd_out_per_million'])],
            rtol=1e-12, atol=0)


def load():
    OUT.mkdir(exist_ok=True, parents=True)
    with (HERE / 'prices.csv').open(encoding='utf-8') as f:
        prices = list(csv.DictReader(f))
    check_prices(prices)
    names = [r['arena'] for r in prices]
    with np.load(ROOT / 'local/axis_scale/mean_win.npz') as f:
        roster = f['models'].astype(str).tolist()
        keys = f['prompts'].astype(str).tolist()
        full = f['combined']
        assert full.shape == (3610, 52) and len(set(keys)) == len(keys)
        assert np.isfinite(full).all() and full.min() >= 0 and full.max() <= 1
        assert np.allclose(full.mean(axis=1), .5)
        assert len(set(names)) == len(prices) and set(names) <= set(roster)
        y = full[:, [roster.index(s) for s in names]]
    train, dev = {}, []
    key_idx = {key: i for i, key in enumerate(keys)}
    with (ROOT / 'local/private/votes.jsonl').open(encoding='utf-8') as f:
        for line in f:
            if '"train"' not in line and '"dev"' not in line:
                continue
            v = json.loads(line)
            if v['split'] == 'train':
                assert v['id'] not in key_idx and v['battle'] not in train
                train[v['battle']] = v['a'], v['b']
            elif v['split'] == 'dev':
                dev.append((key_idx[v['id']], v['a'], v['b'], v['y']))
    assert len(train) == 31456 and len(dev) == 3808
    assert len(set(r[0] for r in dev)) == len(keys)
    by_model = {s: [] for s in roster}
    inputs, outputs = [], []
    fields = ('sum_user_tokens', 'sum_assistant_a_tokens', 'sum_assistant_b_tokens', 'turns')
    for path in sorted((DEFAULT / 'data').glob('train-*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(
                columns=['id', 'model_a', 'model_b'] + ['conv_metadata.' + s for s in fields]):
            for r in batch.to_pylist():
                if r['id'] not in train:
                    continue
                a, b = train.pop(r['id'])
                assert (a, b) == (r['model_a'], r['model_b'])
                x, u, v, turns = [r['conv_metadata'][t] for t in fields]
                assert turns == 1 and x > 0 and min(u, v) >= 0
                inputs.append(x)
                outputs.extend([u, v])
                by_model[a].append(u)
                by_model[b].append(v)
    assert not train and sum(map(len, by_model.values())) == len(outputs)
    ti, to = float(np.mean(inputs)), float(np.mean(outputs))
    lengths = np.array([np.mean(by_model[name]) for name in names])
    rates = np.array([[r['usd_in_per_million'], r['usd_out_per_million']] for r in prices], float)
    reason = np.array([int(r['reasoning_scenario']) for r in prices])
    assert (rates > 0).all()
    def cost(out):
        return np.round((ti * rates[:, 0] + out * rates[:, 1]) / 1000, 12)
    costs = dict(main=cost(lengths), uniform=cost(to), stress=cost(lengths * (1 + reason)))
    write_table('models', [dict(**r, n_train=len(by_model[names[i]]), mean_input=ti,
        mean_output=lengths[i], win=y[:, i].mean(), **{k: c[i] for k, c in costs.items()})
        for i, r in enumerate(prices)])
    metadata = dict(n=len(keys), n_models=len(names), n_train=len(inputs), n_dev_votes=len(dev),
                    mean_input=ti, mean_output=to, zero_outputs=outputs.count(0),
                    excluded=sorted(set(roster)-set(names)), price_source=SOURCE, sha256=SHA,
                    unrestricted_52=float(full.max(axis=1).mean()))
    return names, y, costs, dev, metadata
