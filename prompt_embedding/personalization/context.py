"""Load frozen router and reconstruct a prompt-independent BT comparator without new API calls."""
import csv,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"axis_scale"))
import routing as router
from train import f,base
e=f.e
FIT=e.fit
P=ROOT/"local"
OUT=P/"personalization"
OUT.mkdir(exist_ok=True,parents=True)

def table(name,head,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as s:
        w=csv.writer(s);w.writerow(head);w.writerows(rows)

def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf8")

def inputs():
    data=f.source()[0]
    pid,a,b,y=data[:4]
    tr=data[7]>=0
    assert set(pid[tr]).isdisjoint(pid[~tr]) and len(set(pid[tr]))==29951 and tr.sum()==31456
    matrix,diag,width=FIT.design((),{},a,b,tr)
    bt=FIT.ridge(matrix,diag,np.ones(len(diag)),y[tr],np.zeros(len(diag)))
    with np.load(base.file(-1)) as p:np.testing.assert_allclose(bt,p["strength"],atol=1e-10,rtol=0)
    assert width==1 and len(bt)==52
    best=int(bt.argmax())
    gbwr=(expit(bt[:,None]-bt[None,:]).sum(1)-.5)/51
    assert best==gbwr.argmax()
    # Only read prior experiments. Suppress the exporter for the older weight table.
    with patch.object(router,"csvfile",return_value=None):
        ids,aa,bb,yy,need,logits,utilities,gates,scalar,coef=router.scores(data)
    unique,first,group,count=np.unique(ids,return_index=True,return_inverse=True,return_counts=True)
    U=utilities["combined"]
    q=router.meanwin(U)
    avg=np.zeros((len(unique),len(bt)))
    np.add.at(avg,group,q)
    avg/=count[:,None]
    with np.load(P/"axis_scale"/"mean_win.npz") as old:
        names=old["models"].astype(str)
        np.testing.assert_array_equal(old["prompts"].astype(str),unique)
        np.testing.assert_allclose(old["combined"],avg,atol=1e-12,rtol=0)
        top={t:old[t].argmax(1) for t in ("raw","scalar","fixed","axis","combined")}
    assert names.tolist()==sorted({v[k] for v in map(json.loads,(P/"private"/"votes.jsonl").read_text(encoding="utf8").splitlines()) if v["split"]=="train" for k in "ab"})
    with np.load(P/"axis_scale"/"dev.npz") as old:
        np.testing.assert_array_equal(old["ids"].astype(str),ids)
        for key,v in logits.items():np.testing.assert_allclose(v,old[key],atol=1e-10,rtol=0)
    with np.load(P/"panel_all"/"evaluation"/"loss_predictions.npz") as old:
        np.testing.assert_array_equal(old["dev_id"].astype(str),ids)
        logits["shared"]=old["shared"]
    logits["global"]=bt[aa]-bt[bb]
    with np.load(P/"logloss_pilot"/"semantic_gap_weights.npz") as p:
        np.testing.assert_allclose(logits["shared"],p["logits"],atol=1e-10,rtol=0)
    np.testing.assert_allclose(FIT.nll(yy,logits["global"]).mean(),e.read(P/"logloss_pilot"/"room.json")["dev"]["all"]["loss"]["global"],rtol=0,atol=1e-10)
    assert len(unique)==3610 and len(ids)==3808
    pairs=np.zeros((len(bt),len(bt)),int)
    np.add.at(pairs,(a[tr],b[tr]),1)
    pairs=pairs+pairs.T
    return dict(ids=ids,a=aa,b=bb,y=yy,U=U,logits=logits,unique=unique,first=first,group=group,count=count,
                best=best,names=names,bt=bt,bt_wr=gbwr,avg=avg,train_pairs=pairs,top=top)

def intervals(ids,values):
    _,ix=np.unique(ids,return_inverse=True)
    return e.intervals(ix,np.bincount(ix),values)

def observed(ids,y,base,new):
    before=FIT.nll(y,base)
    after=FIT.nll(y,new)
    correct=(new>0)==y
    previous=(base>0)==y
    ch=(new>0)!=(base>0)
    diff=after-before
    delta=correct.astype(float)-previous
    ci=intervals(ids,[diff,delta])
    return dict(tickets=len(y),prompts=len(set(ids)),before_loss=float(before.mean()),after_loss=float(after.mean()),
        loss_delta=float(diff.mean()),loss_ci=ci[0].tolist(),before_accuracy=float(previous.mean()),
        after_accuracy=float(correct.mean()),accuracy_delta=float(delta.mean()),accuracy_ci=ci[1].tolist(),
        flips=int(ch.sum()),rescued=int((ch&correct).sum()),lost=int((ch&previous).sum()),
        mean_abs_prob_change=float(abs(expit(new)-expit(base)).mean()),
        unchanged_contribution=float(diff[~ch].sum()/len(y)),flipped_contribution=float(diff[ch].sum()/len(y)))
