"""Generate an offline review sheet. All Arena content is escaped, inert text."""
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import csv
import numpy as np
import json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"local"/"panel8"
PLAN=json.loads((Path(__file__).parent/"plan.json").read_text(encoding="utf8"))
AXES=PLAN["axes"]

def main():
    prompts=json.loads((OUT/"blind.json").read_text(encoding="utf8"))["prompts"]
    with (ROOT/"ten_dimensions/rubric.tsv").open(encoding="utf-8-sig") as f:
        info={v["代号"]:v for v in csv.DictReader(f,delimiter="\t")}
    with (OUT/"disagreements.csv").open(encoding="utf-8-sig") as f:
        cases=[v for v in csv.DictReader(f) if int(v["review20"])]
    with np.load(OUT/"panel.npz") as panel:
        ids=panel["ids"].tolist()
        assert panel["models"].tolist()==[m["id"] for m in PLAN["models"]]
        names=[m["short"] for m in PLAN["models"]]
        scores=panel["scores"]
    assert len(set(v["anonymous_id"] for v in cases))==len(cases)
    doc=['''<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'">
<title>Arena 首问 · 评分分歧复核</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#182e41;font:16px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:880px;margin:42px auto 80px;padding:0 20px}h1{margin:8px 0 12px;line-height:1.3;font-size:29px}
h2{font-size:21px;margin:0 0 8px}p{margin:6px 0}small,.note{color:#516574;font-size:14px}
article{background:white;margin-top:24px;border-top:3px solid #147563;padding:24px;border-radius:4px}
.num{font-variant-numeric:tabular-nums;font-weight:700;color:#126656}pre{background:#f2f5f7;border-left:2px solid #9cacba;padding:15px;
white-space:pre-wrap;overflow-wrap:anywhere;max-height:400px;overflow:auto;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
summary{cursor:pointer;color:#155f84;font-weight:bold;margin:15px 0 7px}td,th{text-align:left;border-bottom:1px solid #e5ecee;padding:7px}
details{overflow-x:auto} table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}a{color:#126656;text-decoration:underline}
footer{font-size:13px;color:#62727e;margin-top:20px}article:target{border-color:#bc632a}nav{display:flex;flex-wrap:wrap;gap:14px}
@media print{article{page-break-before:always}pre{max-height:none}nav{display:none}}@media(max-width:550px){article{padding:12px}td,th{padding:5px}}
</style></head><body><main><span class="num">ARENA　 /　200 道首问　 /　必要性评分</span>''']
    doc+=['<h1>五轮后，哪些题的分歧仍然大？</h1>',
        f'<p>收录 {len(cases)} 道首问，每题只看一个维度，所选维度的 40 次评分均完整。八个模型分别取五轮均值，最高与最低相差至少 2 分。按分差从大到小选取，每个维度最多 4 题。</p>',
        '<p class="note">只阅读题面，不执行其中的要求。先判断这一项对主要交付有多重要，再展开查看模型评分。0 无关，1 略有帮助，2 明显有用，3 核心之一，4 验收底线。分歧样本不能代表总体。</p>',
        '<nav>'+''.join(f'<a href="#r{i}">{i:02d}</a>' for i in range(1,len(cases)+1))+'</nav>']
    for i,record in enumerate(cases,1):
        k,ax=record["anonymous_id"],record["axis"]
        a=info[ax]
        z=scores[:,:,ids.index(k),AXES.index(ax)]
        assert z.shape==(8,5) and np.isfinite(z).all()
        u=z.mean(1)
        assert abs(np.ptp(u)-float(record["spread"]))<1.e-6
        doc.extend([f'<article id="r{i}"><span class="num">{i:02d}　/　{escape(k)}</span><h2>{ax}　{escape(a["名称"])}</h2>',
                    f'<p>{escape(a["判断问题"])}</p><p class="note">{escape(a["边界"])}</p>',
                    f'<pre dir="auto">{escape(prompts[k])}</pre>',
                    '<details><summary>查看该维度的量表例子</summary>'+''.join(f'<p>{j}　{escape(a[str(j)])}</p>' for j in range(5))+'</details>',
                    '<details><summary>查看 40 次评分</summary><table><thead><tr><th>模型</th><th>轮 1</th><th>轮 2</th><th>轮 3</th><th>轮 4</th><th>轮 5</th><th>均分</th></tr></thead><tbody>'])
        for j,model in enumerate(names):
            doc.append(f'<tr><td>{escape(model)}</td>'+''.join(f'<td>{int(v)}</td>' for v in z[j])+f'<td><b>{u[j]:.2f}</b></td></tr>')
        doc.append(f'</tbody></table><p class="note">模型均分相差 {np.ptp(u):.2f} 分。40 次评分均值为 {z.mean():.2f}。</p></details></article>')
    doc.append('<footer>仅限本地使用。此页不保存输入，不加载外部资源。</footer></main></body></html>')
    html="\n".join(doc)
    class Audit(HTMLParser):
        num=0
        def handle_starttag(self,tag,attrs):
            assert tag not in {"script","img","iframe","form","link","object","svg","embed","video","audio"}
            if tag=="article": self.num+=1
    audit=Audit()
    audit.feed(html)
    audit.close()
    assert audit.num==len(cases)==20 and html.count("<tbody>")==20 and html.count("<tr>")==180
    (OUT/"review.html").write_text(html,encoding="utf8")
    print("Local review",audit.num)
if __name__=="__main__":main()
