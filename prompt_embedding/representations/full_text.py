"""Keep cached short MiniLM representations, re-encode all chunks of long train prompts offline."""
import os, sys, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'embedding_pilot'))
from encode import verify, WEIGHTS, MODEL_REVISION, LIMIT, TARGET, LOCAL, requests, split
OUT=LOCAL/'representations'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')

def encode_all():
    verify(WEIGHTS)
    info=json.loads((TARGET/'encoder.json').read_text())
    assert info['revision']==MODEL_REVISION and info['limit']==LIMIT==128
    with np.load(TARGET/'first_prompt.npz') as f:
        keep=np.array([split(pid.decode())=='train' for pid in f['keys']])
        keys,x,t=(f[k][keep] for k in ('keys','vectors','tokens'))
    assert len(keys)==29951
    long=np.flatnonzero(t>LIMIT)
    print(len(long),'long training prompts',flush=True)
    prompts=requests()
    # Prefer Anaconda NumPy/PyArrow, allow the local CUDA stack installed for this user.
    import site
    if site.getusersitepackages() not in sys.path:
        sys.path.append(site.getusersitepackages())
    import torch
    from transformers import AutoTokenizer, AutoModel
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False,
        use_safetensors=True).eval().to(device)
    print('device',device,flush=True)
    chunks=[];group=[];weight=[];first=[]
    # Split token IDs rather than characters to leave no part of a prompt unencoded.
    for s in range(0,len(long),64):
        ix=long[s:s+64]
        pack=tokenizer([prompts[keys[i].decode()] for i in ix],truncation=False,padding=False,verbose=False)
        for i,row in zip(ix,pack['input_ids']):
            assert len(row)==t[i] and row[0]==tokenizer.cls_token_id and row[-1]==tokenizer.sep_token_id
            first.append(len(chunks))
            for j in range(1,len(row)-1,LIMIT-2):
                content=row[j:min(j+LIMIT-2,len(row)-1)]
                chunks.append([row[0],*content,row[-1]])
                group.append(i);weight.append(len(content))
    group=np.array(group)
    weight=np.asarray(weight)
    np.testing.assert_array_equal(np.bincount(group,weight,minlength=len(t))[long],t[long]-2)
    print(len(chunks),'chunks',flush=True)
    vectors=np.empty((len(group),384),dtype=np.float32)
    order=np.argsort(weight,kind='stable')
    with torch.inference_mode(),torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
        for start in range(0,len(group),128):
            pos=order[start:start+128]
            batch=tokenizer.pad({'input_ids':[chunks[i] for i in pos]},padding=True,return_tensors='pt',verbose=False).to(device)
            mask=batch.attention_mask[:,:,None].float()
            y=model(**batch).last_hidden_state.float()
            mean=(y*mask).sum(1)/mask.sum(1)
            vectors[pos]=torch.nn.functional.normalize(mean,dim=1).cpu().numpy()
            if start%4096==0:print(start,'of',len(group),flush=True)
    similarity=np.einsum('ij,ij->i',vectors[first],x[long])
    assert float(similarity.min())>.995
    agg=np.zeros_like(x,dtype=np.float64)
    np.add.at(agg,group,weight[:,None]*vectors)
    x[long]=agg[long]/np.linalg.norm(agg[long],axis=1)[:,None]
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1.e-5)
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez(OUT/'semantic.npz',keys=keys,vectors=x,tokens=t)
    report=dict(model=info['model'],revision=MODEL_REVISION,train_prompts=len(t),long_prompts=len(long),
        chunk_limit=LIMIT,content_limit=LIMIT-2,long_chunks=len(group),max_length=int(t.max()),
        min_first_cosine=float(similarity.min()),device=device)
    print(report,flush=True)
    (OUT/'encoder.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':encode_all()
