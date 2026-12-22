"""Local first-request MiniLM baseline, only on existing training/development IDs."""
import os
import sys
import json
from pathlib import Path
import hashlib
import unicodedata
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from prepare import DEFAULT, REVISION, prompt_id, split, dump_json

LOCAL = HERE / "local"
TARGET = LOCAL/"embedding_pilot"
WEIGHTS = Path(os.environ.get("MINILM_MODEL_DIR", LOCAL / "models" / "paraphrase-multilingual-MiniLM-L12-v2")).expanduser().resolve()
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
LIMIT = 128
CHECKSUMS = {
    "model.safetensors":"eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
    "tokenizer.json":"2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
    "config.json":"c06d5b49495f044e6380e68a60538be17a6bd5d1",
    "special_tokens_map.json":"2ea7ad0e45a9d1d1591782ba7e29a703d0758831",
    "tokenizer_config.json":"3c1b565ae10a15a1d0c31096f834af2fd9359e91",
}


def requests():
    with (LOCAL/"private/votes.jsonl").open(encoding="utf8") as f:
        pick={v["battle"]:v["id"] for v in map(json.loads,f) if v["split"] in ("train","dev")}
    assert len(pick)==35264
    prompts={}
    files=sorted((DEFAULT/"data").glob("train-*.parquet"))
    assert len(files)==7
    for p in files:
        meta=DEFAULT/".cache/huggingface/download/data"/(p.name+".metadata")
        if meta.exists(): assert meta.read_text().splitlines()[0]==REVISION
        for batch in pq.ParquetFile(p).iter_batches(batch_size=2048,columns=["id","full_conversation.list.element.user"]):
            for j,battle in enumerate(batch.column(0).to_pylist()):
                pid=pick.pop(battle,None)
                if pid is None or pid in prompts: continue
                turns=batch.column(1)[j].as_py()
                assert len(turns)==1 and turns[0]["user"]["role"]=="user"
                q="\n".join(x["text"] for x in turns[0]["user"]["content"])
                assert pid==prompt_id(q) and split(pid) in ("train","dev")
                prompts[pid]=unicodedata.normalize("NFC",q.replace("\r\n","\n")).strip()
    assert not pick and len(prompts)==33561
    return prompts


def verify(path):
    for name,expected in CHECKSUMS.items():
        f=path/name
        h=hashlib.sha1(f"blob {f.stat().st_size}\0".encode()) if len(expected)==40 else hashlib.sha256()
        with f.open("rb") as src:
            for part in iter(lambda:src.read(1<<20),b""):h.update(part)
        assert h.hexdigest()==expected, name


def main():
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    verify(WEIGHTS)
    print("Verified offline weights",flush=True)
    texts=requests()
    print("Selected",len(texts),"unique train/dev prompts",flush=True)
    probes=json.loads((HERE/"ten_dimensions/probes.json").read_text(encoding="utf8"))
    keys=sorted(texts)
    sentences=[texts[k] for k in keys]+[s for row in probes for s in row[2:]]
    import torch
    from transformers import AutoTokenizer,AutoModel
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False)
    encoder=AutoModel.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().to(device)
    out=np.empty((len(sentences),384),dtype=np.float32)
    lengths=np.zeros(len(sentences),dtype=int)
    order=np.argsort([len(x) for x in sentences],kind="stable")
    size=128
    print("Encoding",device,flush=True)
    with torch.inference_mode(),torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
        for start in range(0,len(sentences),size):
            pos=order[start:start+size]
            packed=tokenizer([sentences[i] for i in pos],truncation=False,padding=False,verbose=False)["input_ids"]
            lengths[pos]=[len(row) for row in packed]
            clipped=[row[:LIMIT-1]+row[-1:] if len(row)>LIMIT else row for row in packed]
            batch=tokenizer.pad({"input_ids":clipped},padding=True,return_tensors="pt",verbose=False).to(device)
            h=encoder(**batch).last_hidden_state.float()
            mask=batch.attention_mask[:,:,None].float()
            z=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
            out[pos]=torch.nn.functional.normalize(z,dim=1).cpu().numpy()
            if start%(64*size)==0:print(start,len(sentences),flush=True)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out,axis=1),1.,atol=1e-5)
    TARGET.mkdir(exist_ok=True,parents=True)
    n=len(keys)
    np.savez(TARGET/"first_prompt.npz",keys=np.array(keys,dtype="S64"),vectors=out[:n],tokens=lengths[:n],
             probes=out[n:].reshape(-1,2,384),probe_tokens=lengths[n:].reshape(-1,2))
    stats=dict(dataset_revision=REVISION,model=MODEL,revision=MODEL_REVISION,n=n,limit=LIMIT,
               precision="amp-fp16-pool-fp32" if device.type=="cuda" else "fp32",
               truncated=int((lengths[:n]>LIMIT).sum()),max_probe_tokens=int(lengths[n:].max()))
    print(stats)
    dump_json(TARGET/"encoder.json",stats)


if __name__=="__main__":
    main()
