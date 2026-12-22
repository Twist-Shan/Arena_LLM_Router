"""Quantify how much a frozen simulated review changes rubric estimates and win probabilities."""
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import fit, build_review as review
from simulated_review import validate
from after_review import blend, read
from verify import verify


def main():
    comparison,plan=validate()
    base=review.OUT
    dest=base/("simulated_ai_"+review.digest(review.encode(comparison))[:12])
    assert read(dest/"comparison.json")==comparison
    with (review.OPEN/"sample_index.jsonl").open(encoding="utf8") as f:
        keys={v["id"]:v["sha256"] for v in map(json.loads,f)}
    data=fit.load_data()
    ids,a,b,y,tags,x,shape,folds,teacher,names=data
    new,counts=blend(teacher,keys,plan,comparison["raw_scores"])
    d2=(*data[:8],new,names)
    tr=folds>=0
    dev=~tr
    source=read(dest/"changes.json")
    assert counts==source["counts"]
    u=verify(data,base)
    v=verify(d2,dest,mixture=False)
    np.testing.assert_array_equal(u["no_judge_stack"],v["no_judge_stack"])
    print("Reproduced original and revised predictions")
    change={}
    for k in ("stack","plus_both"):
        p,q=expit(u[k]),expit(v[k])
        loss_change=fit.nll(y[dev],v[k])-fit.nll(y[dev],u[k])
        np.testing.assert_allclose(loss_change.mean(),source["after_minus_before"][k]["delta"],atol=1e-12)
        change[k]=dict(before=float(fit.nll(y[dev],u[k]).mean()),after=float(fit.nll(y[dev],v[k]).mean()),
                       mean_abs_change_probability=float(abs(q-p).mean()),
                       p95_abs_change_probability=float(np.quantile(abs(q-p),.95)),
                       flipped_votes=int(((q>.5)!=(p>.5)).sum()),
                       delta=source["after_minus_before"][k])
    j=list(fit.SETTINGS).index("plus_both")
    with np.load(base/"predictions.npz") as orig, np.load(dest/"predictions.npz") as alt:
        delta=fit.nll(y[tr],alt["train_logits"][:,j])-fit.nll(y[tr],orig["train_logits"][:,j])
        raw_oof=dict(mean=float(delta.mean()),by_fold=[float(delta[folds[tr]==k].mean()) for k in range(5)])
    old_est=fit.student(ids,x,tr,teacher)[0][dev]
    new_est=fit.student(ids,x,tr,new)[0][dev]
    _,take=np.unique(ids[dev],return_index=True)
    movement=np.abs(old_est[take]-new_est[take])*4
    assert len(movement)==3610
    raw={"source":"simulated_ai","n_dev_votes":int(dev.sum()),"n_dev_unique":len(take),
         "n_anchors_changed":sum(not np.array_equal(new[k],teacher[k]) for k in teacher),
         "original_annotations":len(teacher),"counts":counts,
         "per_cell_mean_abs_change_0_to_4":float(movement.mean()),
         "per_cell_p95_abs_change_0_to_4":float(np.quantile(movement,.95)),
         "per_axis_mean_abs_change_0_to_4":dict(zip(review.AXES,movement.mean(0).tolist())),
         "dev_predictions":change,"fixed_model_training_oof_delta":raw_oof}
    fit.dump_json(dest/"effect.json",raw)
    lines=["# 第四次 AI 试标记录","","模拟一名评审，未收集真人评分。先按题面和量表独立打分，锁定后对照原三轮中位数。原批次中的 12 题优先覆盖分歧，另 8 题随机抽取。这一批只适合检查评分边界。","",
           "从左到右依次为 K 知识、R 推理、M 数学、I 实现、F 材料、E 讲解、G 创意、C 格式、V 核实、Q 澄清。0 至 4 表示必要程度，问号表示无法判断。变化一栏从旧分指向模拟分。","","| 编号 | 模拟评分 | 原中位数 | 变化 | 本次理由 |","|---|---|---|---|---|"]
    for line in (base/"simulated_ai_01.jsonl").read_text(encoding="utf8").splitlines():
        r=json.loads(line)
        key=r["id"]
        new_code=comparison["raw_scores"][r["rater"]][key]
        old_code=comparison["previous_median"][key]
        diff="，".join(k+b+"→"+a for k,a,b in zip(review.AXES,new_code,old_code) if a!=b) or "一致"
        lines.append(f'| {key} | `{new_code}` | `{old_code}` | {diff} | {r["note"]} |')
    lines.extend(["","[模拟评分原文件](../simulated_ai_01.jsonl) · [逐维对照](comparison.json) · [复测结果](effect.json)"])
    (dest/"ratings.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(raw)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
