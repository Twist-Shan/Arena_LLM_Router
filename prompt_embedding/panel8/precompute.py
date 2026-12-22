"""Optional. Cache only fully collected targets while other judges are still scoring."""
from assemble8 import read_scores, IDS, OUT, ledger, M, R, NAMES
from evaluate import arguments, train, signature, read_panel, GPT, mean, threadpool_limits

def warm():
    records=ledger()
    scores,done=read_scores(records)
    for d in records:
        if d.get("finish")=="content_filter":
            done[NAMES.index(d["m"]),d["r"]-1,d["i"]]=True
    ready=done.all(2)
    data,_,rows,reps=arguments()
    indices={row["id"]:i for i,row in enumerate(rows[:5000]) if row["part"]=="train"}
    rank=[indices[k] for k in IDS]
    keys=[rows[i]["key"] for i in rank]
    assert len(set(keys))==200 and not set(keys).intersection(data[0][data[7]<0])
    labels,_,gpt=read_panel(GPT)
    old_order=[labels.index(label) for label in IDS]
    targets={"old":reps["N"][:5000][rank]}
    for j in range(3):
        targets[f"gpt_r{j+1}_mean"]=mean(gpt[:,j],0)[old_order]
    x=scores/4.
    for i in range(M):
        for j in range(R):
            if ready[i,j]:
                targets[f"m{i+1}_r{j+1}"]=x[i,j]
        if ready[i,:3].all():
            targets[f"m{i+1}_mean3"]=mean(x[i,:3],0)
        if ready[i].all():
            targets[f"m{i+1}_mean"]=mean(x[i],0)
    for j in range(R):
        if ready[:,j].all():
            targets[f"r{j+1}_mean"]=mean(x[:,j],0)
    if ready[:,:3].all():
        targets["all_mean3"]=mean([targets[f"m{i+1}_mean3"] for i in range(M)],0)
    train(data,keys,targets,OUT/"evaluation_cache",signature(data,keys),2)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        warm()
