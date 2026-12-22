"""Render the main research argument and attach the underlying experiments in place."""
from pathlib import Path
from html import escape
from collections import Counter
import re
from narrative import exhibits, paragraph
from reading import render_report, CHAPTER_CODES
from math_typeset import typeset

HERE = Path(__file__).resolve().parent
LABELS = {'P':'研究目的','M':'设定与方法','R':'主要结果','C':'选择与依据'}


def textline(s):
    return re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',s)


def read_experiments():
    records = {}
    for line in (HERE/'experiments.txt').read_text('utf8').splitlines():
        if not line.strip(): continue
        key, value = line.split(' ', 1)
        if key=='#': continue
        if key=='##':
            slug, short, title=value.split('|')
            assert slug not in records
            lines=[]
            records[slug]=(short,title,lines)
            continue
        lines.append((key,value))
    assert len(records)==39
    return records


def calculator():
    return r"""<div class="loss-demo" id="loss-example">
    <div class="labhead"><b>对数损失与准确率的两票算例</b><button type="button" id="loss-reset">恢复示例</button></div>
    <div class="labcontrol"><label for="loss-p">第一张票预测 A 获胜的概率</label>
    <input id="loss-p" type="range" min="1" max="99" step="1" value="80"><output for="loss-p" id="loss-pct">80%</output></div>
    <div class="tablewrap" tabindex="0"><table aria-label="两张示例票的对数损失">
    <thead><tr><th scope="col">用户选择</th><th scope="col">预测 A</th><th scope="col">预测正误</th><th scope="col">单票损失</th></tr></thead>
    <tbody><tr><td>第一票选 A</td><td id="prob-a">80%</td><td id="hit-a">对</td><td>\(-\ln\) <span id="winner-a">0.80</span> \(\approx\) <span id="loss-a">0.223</span></td></tr>
    <tr><td>第二票选 B</td><td>60%</td><td>错</td><td>\(-\ln 0.40\approx\) <span>0.916</span></td></tr></tbody></table></div>
    <p class="live-average">两票平均　\((\)<span id="num-first">0.2231</span>\(+\,0.9163)/2\approx\)<b id="num-mean">0.5697</b></p>
    <div class="labanswer" aria-live="polite"><span>准确率 \(\widehat{\mathrm{Acc}}\)　<output id="hit-avg">50%</output></span><span>平均损失 \(\mathcal L_{\log}\)　<output id="loss-avg">0.570</output></span></div>
    <p class="aside-note">第二张票实际选 B，给 B 的概率固定为 40%。计算使用未舍入的损失，页面只显示近似值。</p></div>"""


def link_metric(title):
    definitions = (
        ('改选题数', 'topmodel'), ('改选首问', 'topmodel'), ('预测误差降幅', 'eq-e4'),
        ('损失差', 'eq-metricdiff'), ('损失降幅', 'eq-metricdiff'),
        ('Log-loss', 'scoring'), ('对数损失', 'scoring'), ('负对数似然', 'scoring'),
        ('准确率', 'eq-accuracy'), ('阳性占比', 'labels'), ('斜率惩罚', 'eq-regularization'),
        ('等级相关', 'eq-rankcorr'), ('核心重叠率', 'eq-e3'), ('同分', 'dimensions'),
        ('κ', 'eq-e9'), ('必要性', 'dimensions'), ('N × D', 'eq-e8'), ('[N, D]', 'eq-e8'),
        ('Raw Mean', 'eq-aggregation'),
        ('Rank-based', 'eq-aggregation'), ('折外损失', 'cohort'), ('预测胜率', 'votes'),
        ('升级收益', 'eq-upgrade'), ('预计相关票', 'pairing'),
        ('留出投票修正', 'eq-e16'), ('辅助模型预测', 'eq-e16'),
        ('有效样本量', 'eq-ess'), ('DR 增益', 'eq-opegain'), ('IPS 增益', 'eq-opegain'),
        ('DR 胜率', 'eq-e16'), ('IPS 胜率', 'eq-e16'), ('预计覆盖首问', 'eq-distinct'),
        ('检出率', 'eq-powerstats'), ('功效', 'eq-powerstats'), ('误报率', 'eq-powerstats'),
        ('覆盖率', 'eq-powerstats'), ('方差', 'eq-powerstats'), ('偏差', 'eq-powerstats'),
        ('DR 门槛', 'eq-threshold'), ('IPS 门槛', 'eq-threshold'), ('预测互补性', 'eq-e24'),
        ('净增益', 'eq-e26'), ('美元 / 千次', 'eq-e14'), ('逐点 95%', 'term-ci'),
        ('置信区间', 'term-ci'), ('95% 区间', 'term-ci'),
    )
    if title in ('IPS', 'DR'):
        return f'<a class="metric-link" href="#eq-e16" title="查看{title}的计算方法">{title}</a>'
    for term, target in definitions:
        if term in title:
            return f'<a class="metric-link" href="#{target}" title="查看{term}的定义和计算方法">{title}</a>'
    return title


def metric_index():
    out=['<section id="definitions" class="backmatter"><h2>指标与计算方法速查</h2><p>点击指标名可回到使用它的小节。胜率以小数参与计算，表格用百分数显示。两个胜率相减再乘 100，单位是百分点。</p>']
    out.append('<div class="term-tools" role="search" aria-label="检索指标"><label for="term-query">查找指标</label><input id="term-query" type="search" autocomplete="off" placeholder="输入关键词，如 覆盖率、κ、DR"><span id="term-count" role="status"></span><button id="term-clear" type="button">清空</button></div>')
    group=False
    for row in (HERE/'metrics.txt').read_text('utf8').splitlines():
        if not row.strip(): continue
        if row.startswith('# '):
            if group:out.append('</dl>')
            group=True
            out.append('<h3>'+row[2:]+'</h3><dl class="terms">')
        else:
            anchor,name,desc=row.split(' :: ')
            marker=' id="term-ci"' if name=='95% 置信区间' else ''
            out.append(f'<div{marker}><dt><a href="#{anchor}">{name}</a></dt><dd>{desc}</dd></div>')
    out.append('</dl></section>')
    return ''.join(out)


def render(fragments,refs,packed):
    data=exhibits(fragments)
    # The shared exhibit library also serves the slides. These controls do not
    # estimate policy gains under the reference opponent distribution.
    for code in ('e10','t43','t53','t55','e11','e12','t44','t45','t46','t47','f4'):
        data.pop(code)
    records=read_experiments()
    lines=(HERE/'main_text.txt').read_text('utf8').splitlines()
    front={k for ln in lines if ln.startswith('@ ') for k in ln[2:].split()}
    counters=Counter()
    toc=[]
    content=[]
    push=content.append
    experiment_titles={}
    owner={}
    equations={}
    example=False
    findings_open=False
    for raw in lines:
        if raw.startswith('# '):
            chapter=raw.split('|')[0][2:]
            seq=0
        if raw.startswith(': '):
            marker=raw.split(' ')[1]
            if marker=='-':continue
            assert marker not in equations
            seq+=1
            chap=CHAPTER_CODES[chapter]
            equations[marker]=f'{chap}.{seq}'
    def label(prefix,extra):
        name=('附' if extra else '')+prefix
        counters[name]+=1
        return name+' '+str(counters[name])
    def take(code,extra=False):
        if code=='calculator':return calculator()
        if code.startswith('e'):
            assert extra and code in equations
            data.pop(code)
            return f'<a class="mathref" href="#eq-{code}">查看公式 ({equations[code]})</a>'
        if extra and code in front:return ''
        html=(data.pop(code).replace("开发票","开发集投票").replace("训练票","训练集投票")
              .replace("开发损失","开发集损失").replace("四种采票方案","四种采样方案")
              .replace("其余七家的平均值","其余七个模型的平均值"))
        if code.startswith('t'):
            html=html.replace('核心 ≥ 3',r'核心 \(\ge 3\)')
            html=html.replace('节省 = 1 − 达到同一预测胜率的路由费用 / 单用 Pro 费用','按相同预测胜率比较路由与单用 Pro 的费用')
            if code=='t59':
                html=re.sub('设 t=sign.*?十维线性得分。','按两题升级收益之差的绝对值加权，拟合线性排序分数。',html)
                html=re.sub('令 pᵢ=σ.*?升级收益。','在训练期以连续概率满足配额约束，最大化标准化升级收益。评价期按分数排序。',html)
            html=html.replace('(r−1)/(n−1)',r'\((r-1)/(n-1)\)').replace('sᵢⱼ = aⱼ + bⱼ zᵢ + εᵢⱼ',r'\(s_{ij}=a_j+b_j z_i+\varepsilon_{ij}\)').replace('bⱼ 为正',r'\(b_j\) 为正')
            html=re.sub(r'(<th\b[^>]*>)([^<>]+)(</th>)',lambda h:h[1]+link_metric(h[2])+h[3],html)
            html=re.sub(r'(?<=class="tableNo">)表 \d+',label('表',extra),html)
        elif code.startswith('f'):
            html=re.sub(r'图 \d+',label('图',extra),html)
        return html

    def note(ids,caption):
        push('<details class="extra"><summary>'+caption+'</summary>')
        push('<div class="addenda">')
        for slug in ids.split():
            short,title,steps=records.pop(slug)
            experiment_titles[slug]=short
            owner[slug]=section_no
            push(f'<article class="study" id="record-{slug}"><h4>{title}</h4>')
            stage=''
            for action,v in steps:
                if action in LABELS:
                    assert stage==dict(P='',M='P',R='M',C='R')[action]
                    stage=action
                    push(f'<p class="stage-{action}"><b class="minilabel">{LABELS[action]}</b>'+paragraph(v)[3:-4]+'</p>')
                elif action=='+':
                    push(paragraph(v))
                elif action=='~':
                    push('<h5>'+escape(v)+'</h5>')
                elif action=='@':
                    for item in v.split():push(take(item,True))
                else:raise ValueError(action)
            assert stage=='C'
            push('</article>')
        push('</div>')
        push('</details>')

    def make_table(caption,rows):
        headers=[v.strip() for v in rows[0][2:].split('|')]
        wide=len(headers)==3 and any(len(row.split('|')[1].strip())>18 for row in rows[1:])
        cls=' brief-wide' if wide else ''
        if len(headers)==4 and headers[1]=='任务举例': cls+=' dimensions'
        push(f'<div class="tablewrap brief{cls}" tabindex="0"><table><caption><span class="tableNo">{label("表",False)}</span>{caption}</caption><thead><tr>')
        for col in headers:push(f'<th scope="col">{link_metric(col)}</th>')
        push('</tr></thead><tbody>')
        for row in rows[1:]:
            cell=[v.strip() for v in row[2:].split('|')]
            assert len(cell)==len(headers),(caption,cell)
            push('<tr class="pick">' if row[0]=='*' else '<tr>')
            for c in cell:push('<td>'+textline(c)+'</td>')
            push('</tr>')
        push('</tbody></table></div>')

    i=0
    open_topic=False
    while i<len(lines):
        ln=lines[i].strip()
        i+=1
        if not ln:continue
        action,_,value=ln.partition(' ')
        if action in ('#','##'):
            if open_topic:
                push('</section>')
                open_topic=False
            key,short,title=value.split('|')
            if action=='#':
                if findings_open:
                    push('</section>')
                    findings_open=False
                if key=='findings':
                    findings_open=True
                    push(f'<section class="findings" id="findings"><h2>{title}</h2>')
                    continue
                toc.append((key,short,[]))
                if key=='overview':
                    push(f'<div class="hero" id="overview"><div class="overline"><i></i>LLM ROUTER　 /　 ARENA 人类偏好实验</div><h1>{title}</h1></div>')
                else:
                    code=CHAPTER_CODES[key]
                    heading=f'第 {int(code):02d} 章' if code.isdigit() else f'附录 {code}'
                    push(f'<div class="chapter" id="{key}"><div class="chapterNo">{heading}　/　{short}</div><h2>{title}</h2></div>')
            else:
                open_topic=True
                kids=toc[-1][2]
                kids.append((key,short,len(kids)+1))
                section_no=f'{CHAPTER_CODES[toc[-1][0]]}.{len(kids)}'
                push(f'<section class="topic" id="{key}"><h3><span>{section_no}</span>{title}</h3>')
        elif action=='topkplot':
            from base64 import b64encode
            png=HERE/'snapshot/best_selection/topk.png'
            payload=b64encode(png.read_bytes()).decode('ascii')
            num=label('图',False)
            push(f'<figure id="topk-plot"><img src="data:image/png;base64,{payload}" width="2300" height="1760" style="height:auto" loading="eager" role="button" tabindex="0" alt="放大{num}，Top-K 个性化选模增益和置信区间" aria-describedby="topk-caption"><figcaption id="topk-caption"><b>{num}　候选数量与按题选模收益。</b>{escape(value)}</figcaption></figure>')
        elif action=='judgemap':
            from base64 import b64encode
            png=HERE/'snapshot/panel8/judge_map.png'
            payload=b64encode(png.read_bytes()).decode('ascii')
            num=label('图',False)
            push(f'<figure id="judge-map"><img src="data:image/png;base64,{payload}" width="2660" height="1377" style="height:auto" loading="eager" role="button" tabindex="0" alt="放大{num}，八位评审的重复评分方差与两两距离" aria-describedby="judge-caption"><figcaption id="judge-caption"><b>{num}　八位评审的重复评分方差与两两距离。</b>{escape(value)}</figcaption></figure>')
        elif action=='%':
            links=value.split('|')
            assert len(links)%2==0
            push('<div class="local-links" role="group" aria-label="相关内容">')
            for target,label_text in zip(links[::2],links[1::2]):
                push(f'<a href="#{escape(target)}">{escape(label_text)}</a>')
            push('</div>')
        elif action=='&':
            anchor,stage,question,estimate,note_text=value.split('|')
            if not lines[i-2].startswith('& '):
                push('<ol class="research-questions" aria-label="三个研究问题与主要结果">')
            push(f'<li><a href="#{escape(anchor)}"><span class="phase">{escape(stage)}</span>'
                 f'<span class="question">{escape(question)}</span><strong>{escape(estimate)}</strong>'
                 f'<span class="result-note">{escape(note_text)}</span></a></li>')
            if i==len(lines) or not lines[i].startswith('& '):
                push('</ol>')
        elif action=='###':
            if open_topic and key=='families':
                counters['experiment']+=1
                push(f'<h4 id="study-{counters["experiment"]}" class="experiment-heading">{escape(value)}</h4>')
            elif findings_open and value.startswith('3　'):
                push('<h4 id="future">'+escape(value)+'</h4>')
            else:push('<h4>'+escape(value)+'</h4>')
        elif action=='@':
            for item in value.split():push(take(item))
        elif action=='~':note(*value.split('|',1))
        elif action=='=':
            rows=[]
            while i<len(lines) and lines[i].startswith(('| ','* ')):
                rows.append(lines[i])
                i+=1
            make_table(value,rows)
        elif action=='[':
            assert not example
            example=True
            push(f'<details class="extra worked"><summary>示例　{escape(value)}</summary><div class="example-body">')
        elif action==']':
            assert example
            example=False
            push('</div></details>')
        elif action==':':
            marker,tex=value.split(' ',1)
            assert example==(marker=='-'),marker
            target='' if example else f' id="eq-{marker}"'
            ref='' if example else f'<a class="mathnum" href="#eq-{marker}" aria-label="公式 {equations[marker]}">({equations[marker]})</a>'
            push(f'<div class="mathblock"{target}><div class="mathbody">\\[{tex}\\]</div>{ref}</div>')
        elif action=='!':
            kind,selection,reason=value.split('|')
            assert open_topic and all((kind,selection,reason))
            counters['decision']+=1
            rationale='结果解读' if kind in ('第一阶段结论','第二阶段结论','主实验结论','当前判断','现有证据') else '选择依据'
            push(f'<div class="decision"><div><b>{escape(kind)}</b><p>{textline(selection)}</p></div>'
                 f'<div><b>{rationale}</b><p>{textline(reason)}</p></div></div>')
        elif action=='>':push('<p class="opening">'+textline(value)+'</p>')
        else:push('<p>'+textline(ln)+'</p>')
    if open_topic or findings_open:
        push('</section>')
    assert not records and [k for k,_,_ in toc]==list(CHAPTER_CODES),records.keys()
    push(metric_index())
    toc.append(('reference','数据与复现',[]))
    push('<section class="backmatter" id="reference"><h2>数据来源与复现</h2>')
    push(next(f for f in fragments if f.startswith('<p>数据源为 ')))
    push('<p>路由增益、区间和损失差均用未舍入数据计算。除同时区间与模拟误差外，区间为逐项 95% 置信区间。开发集用于多轮方案比较。除单独说明外，逐项区间未对跨方案选择作校正，相关结果用于探索性分析。</p>')
    push('<p>附表的随机种子用于复现同一程序的随机选择。模型池中“出场票数”统计含该模型的有效票。</p>')
    push('<details class="extra"><summary>数据划分、随机种子、候选模型版本与历史单价</summary><div class="addenda">'+take('t78',True)+take('t79',True)+'</div></details>')
    push('<details id="sources" class="extra"><summary>按实验查找脚本、结果表与复核方法</summary><div class="addenda"><p>以下路径相对于仓库中的 <code>prompt_embedding/</code>。离线阅读无需安装依赖。在该目录运行 <code>python -X utf8 report/build.py</code>，即可用 Python、Node.js 和随附的 KaTeX 0.16.22 重建报告。下表中 <code>local/</code> 表示复算产生的文件。重建页面所需的汇总数据和图片保存在 <code>report/snapshot/</code>，逐题复核需另备原始数据和相应的实验输出。运行 <code>python report/check_rates.py</code> 可核对 5 美元档逐题 IPS 与 DR 估计。以下链接跳至对应实验记录。</p><div class="sources">')
    shared={'accuracy':'bt','augment':'discovery','strength':'scale','anchors':'discovery','reconstruct':'redundancy','semantic':'models','mixture':'models','baseline':'models','difficulty':'review','direct':'coverage','topmodel':'matching','optimum':'adaptive'}
    for k,desc in experiment_titles.items():
        if k=='difficultycheck':
            files='pass_rate_pilot/difficulty_check.md'
        else:
            files=refs[shared.get(k,k)][1]
        if k=='topmodel': files='ope/topk.py · ope/plot_topk.py · local/best_selection/topk.csv · local/best_selection/rankings.json · ope/unconstrained.py · ope/unconstrained.md · local/best_selection/results_29.json · '+files
        if k=='anchors': files='ten_dimensions/README.md · ten_dimensions/rubric.tsv · local/ten_dimensions/probe_cases.csv'
        push(f'<div><a href="#record-{k}">{owner[k]}　{desc}</a><code>{escape(files)}</code></div>')
    push('</div></div></details></section><div class="end">Arena · LLM Router　 /　 <a href="#overview">返回研究问题 ↑</a></div>')
    assert not data and len(experiment_titles)==39 and set(refs)-{'passrate','axes','matching','scalar'}<=experiment_titles.keys(),list(data)
    assert counters['decision']==sum(len(group[2]) for group in toc)==25 and counters['表']==25 and counters['experiment']==3
    assert not example and all(f'e{i}' in equations for i in range(1,27) if i not in (10,11,12))
    return typeset(render_report(''.join(content),toc,packed))
