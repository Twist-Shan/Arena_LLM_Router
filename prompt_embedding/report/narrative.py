"""One research question per block. Reuse checked exhibits from the data builder."""
from html import escape
from pathlib import Path
import re
from reading import allocation_demo, render_report

HERE=Path(__file__).resolve().parent
LABELS={'P':'目的','M':'设定与方法','R':'结果','C':'结论'}

def paragraph(text):
    return '<p>'+re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',escape(text))+'</p>'

def exhibits(fragments):
    # Tables, formulas and plots have independent namespaces and are each used exactly once.
    out={}
    for prefix,begin in [('t','<div tabindex="0" class="tablewrap'),('e','<div class="eq">'),('f','<figure id="fig')]:
        for i,html in enumerate((b for b in fragments if b.startswith(begin)),1):
            if prefix=='t':
                assert f'表 {i}<' in html
                html=html.replace('<caption class="sr">','<caption>')
            out[prefix+str(i)]=html
    assert len(out)==79+26+17
    out['budget']=next(b for b in fragments if 'id="compareOut"' in b)
    out['pair']=next(b for b in fragments if 'id="pairtool"' in b)
    out['demo']=allocation_demo().replace('分配示意　','示意图　')
    return out

def intro():
    return """<section class="hero" id="overview">
    <div class="overline"><i></i>LLM ROUTER　 /　 ARENA 人类偏好实验</div>
    <h1>相同预算下，按题选模型能提高胜率吗？</h1>
    <p class="dek">根据用户的问题选择一款模型来回答，叫作<strong>路由</strong>。假设 100 道题里只能有 23 道交给高价模型。按题挑选这 23 道，能比随机挑选赢得更多用户投票吗？</p>
    <h2>一场对战，怎样判定哪款模型赢？</h2>
    <p>在 Arena 上，两款大语言模型（LLM）回答同一个问题。用户看到两份匿名回答 A 和 B。<strong>用户选哪份，写出这份回答的模型就赢这一票。</strong>选 A 时，A 得 1，B 得 0。选 B 时，A 得 0，B 得 1。</p>
    <p>例如，两份回答都把数学题做对了，用户更喜欢 A 的解释，A 就赢。后文的 AI 评审负责给题目的能力需求打分，胜负由用户决定。<strong>平局和“两份都差”等没有明确赢家的票，分子和分母都不计。</strong>全文的胜率都以用户明确选出一方为条件。</p>
    <h2>从真实投票怎么算一款模型的胜率？</h2>
    <p><strong>实测胜率 = 赢的场数 ÷ 该模型参加且分出胜负的场数。</strong>先指定对手范围，再数票。以第 5.4 节使用的 9,362 张票为例，以下两行算的都是 Gemini 2.5 Pro（简称 Pro）的胜率。</p>
    <dl class="counts">
      <div><dt>只看与 DeepSeek R1 的直接对战</dt><dd>Pro 赢 29 场，R1 赢 17 场</dd><dd>29 ÷ 46 = <strong>63.04%</strong></dd></div>
      <div><dt>看 Pro 实际遇到的全部对手</dt><dd>Pro 赢 905 场，输 349 场</dd><dd>905 ÷ 1,254 = <strong>72.17%</strong></dd></div>
    </dl>
    <p>第一行回答“Pro 和 R1 交手时，用户多常选 Pro”。第二行把 Pro 遇到的对手全算进去，交手越多的对手权重越大。Pro 没出场的票，两行都不计。</p>
    </section>
    <section class="primer" id="rates">
    <h2>路由策略的胜率怎么算？</h2>
    <p>为了让每款模型都按同一规则接受评价，我们规定一种对战方式。等概率抽一道题，让路由器选一款模型，再从其余模型中等概率抽一款作对手。<strong>用户更喜欢路由器所选模型的概率，就是策略胜率。</strong>计算时先平均对手，再平均题目。</p>
    <h3>第一步，固定一道题，算每款模型的平均胜率</h3>
    <p>下面用假设的数字演算。模型池有 A、B、C 三款。在编程题上，A 对 B 和 A 对 C 的胜率都是 70%，B 对 C 的胜率是 50%。每款模型只和另外两款比。</p>
    <div class="worked">
      <p><b>选 A</b>对 B 有 70% 的机会赢，对 C 也有 70%。平均胜率为 (70% + 70%) ÷ 2 = <strong>70%</strong>。</p>
      <p><b>选 B</b>对 A 有 30% 的机会赢，对 C 有 50%。平均胜率为 (30% + 50%) ÷ 2 = <strong>40%</strong>。</p>
    </div>
    <h3>第二步，保持调用次数相同，比较两种分配</h3>
    <p>再加一道写作题，假设两款模型的优势刚好反过来。两道题里 A 和 B 必须各用一次，C 只参与对战评价。随机分配时，抛一次公平硬币决定谁做编程题，另一款做写作题。</p>
    <div class="tablewrap worked-table" tabindex="0"><table><caption>演算示例　每个百分数都表示对随机对手的胜率</caption>
    <thead><tr><th scope="col">题目</th><th scope="col">选 A</th><th scope="col">选 B</th><th scope="col">随机分配的期望</th><th scope="col">按题分配</th></tr></thead>
    <tbody>
    <tr><td>编程</td><td>70%</td><td>40%</td><td>½ × 70% + ½ × 40% = 55%</td><td>选 A，70%</td></tr>
    <tr><td>写作</td><td>40%</td><td>70%</td><td>½ × 40% + ½ × 70% = 55%</td><td>选 B，70%</td></tr>
    <tr class="pick"><td>两题平均</td><td>55%</td><td>55%</td><td><strong>55%</strong></td><td><strong>70%</strong></td></tr>
    </tbody></table></div>
    <p><strong>路由增益 = 按题分配的胜率 − 随机分配的胜率。</strong>例子里是 70% − 55% = 15 个百分点。两种策略使用的模型和次数完全一样，差别来自把哪道题交给谁。</p>
    <h3>真实数据里，一道题只有一场对战怎么办？</h3>
    <p>如果这道题只记录了 B 对 C，路由器却选了 A，这张票无法告诉我们 A 会不会赢。即使 A 出场一次，也只知道它对一个对手的一次结果。要填出上表那样的概率，我们分两步做实验。</p>
    <p><strong>先检验能否预测用户投票。</strong>第 1 至 4 章先告诉预测器出场的是哪两款模型，让它预测用户会选谁。猜对的票数除以总票数是<strong>赢家预测准确率</strong>。例如，预测 A 赢的概率为 80%，用户选了 B，预测器猜错，B 赢一票。</p>
    <p><strong>再检验按题选择有没有收益。</strong>第 5 章让策略自己选模型。先算路由器预测的胜率，再用训练时留出的真实票修正估计。主实验从 25 款模型中选，逐题对其余 24 款等权平均。同一题有多张票时先在题内平均，再把 9,200 道题等权平均。</p>
    <p class="bridge">因此，准确率回答“能否猜中已经发生的投票”，策略胜率回答“按这套规则选出的模型，有多大机会赢”。下文先从能直接核对的投票开始。</p>
    </section>"""

def glossary():
    groups = [
        ('对战与预测', [
            ('overview','判胜与实测胜率','只数用户明确选出赢家的票。指定对手范围后，某模型赢的票数除以它出场的票数。'),
            ('passrate','通过率','通过客观核验的回答数除以能核验的回答数。同一场可以两份都对，也可以两份都错。'),
            ('bt','两两胜率与 BT','对一道题、指定两款模型，用户选择其中一方的概率。BT 用双方的实力分之差预测该概率。'),
            ('matching','赢家预测准确率','在已知双方的对战中，预测赢家与用户选择一致的票数占比。'),
            ('bt','对数损失','每票取实际赢家的预测概率，算它的负自然对数，再对所有票求平均。越小越好。'),
        ]),
        ('题面表示与评分', [
            ('anchors','题面向量','用一组数描述一道题。本文的十维向量按固定顺序记录十项能力的必要性。'),
            ('difficulty','必要性与难度','必要性衡量缺少某项能力的影响，难度衡量完成该项操作有多复杂。两者都按维度打分。'),
            ('models','直接评分与估分','前者由评审直接读题打分，后者用已有标注训练回归模型，再从新题的文字推算分数。'),
            ('repeats','评分一致性 κ','比较评审在同题上的分歧与随机配对的分歧。完全一致时为 1，和随机配对一样时为 0。'),
            ('scalar','区分度','由人类投票学到的分差调整系数。整体调整对所有模型的分差用同一乘数，逐维调整允许不同能力分别变化。'),
        ]),
        ('选模型与算收益', [
            ('rates','单题平均胜率','固定题目和模型，把它对其余各款模型的获胜概率相加，再除以对手数。'),
            ('frontier','策略胜率','每题按调用概率对可选模型的单题平均胜率加权，再对不同题等权平均。'),
            ('quota','配额与分配','配额决定每款模型各占多少请求。分配决定怎样把这些请求分给各款模型。'),
            ('quota','同配额路由增益','调用比例相同，按题分配的策略胜率减随机分配的策略胜率。用百分点表示。'),
            ('frontier','成本与表现前沿','对于每个千次请求预算上限，在可行方案中能达到的最高平均胜率。'),
            ('theory','模型互补性','两款模型的相对优势随题目变化，给按题分配留下的收益空间。对照可以是同配额随机策略或较强单模。'),
        ]),
        ('如何评价估计结果', [
            ('ope','五折交叉拟合','每次用其他四组训练，在剩下一组评价。轮换五次，使每道题都在训练范围之外被评价一次。'),
            ('ope','配对概率','历史系统在给定题目与背景下安排某两款模型出场的概率。它与用户选择其中一款的概率含义不同。'),
            ('ope','逆概率加权 IPS','按目标对手权重与历史配对概率的比值，对实际获胜记录加权。'),
            ('quota','双重稳健估计 DR','辅助模型的平均胜率预测，加上留出投票提供的加权误差修正。'),
            ('cohort','95% 置信区间','描述抽样波动带来的不确定性。若增益区间跨过零，这批数据还不能确定增益方向。'),
            ('power','偏差与方差','偏差衡量多次模拟的平均估计偏离真值多少。方差衡量这些估计在均值周围的波动。'),
            ('power','覆盖率与检出率','覆盖率统计区间包含真值的比例。检出率统计存在真实收益时，区间排除零的比例。'),
        ]),
    ]
    items=['<section id="definitions" class="primer"><h2>关键定义速查</h2>']
    for title,rows in groups:
        items.append(f'<h3>{title}</h3><dl class="terms">')
        for anchor,name,explanation in rows:
            items.append(f'<div><dt><a href="#{anchor}">{name}</a></dt><dd>{explanation}</dd></div>')
        items.append('</dl>')
    return ''.join(items)+'</section>'

def closing():
    return """<section id="findings" class="findings"><h2>研究结论</h2>
    <h4>读题能更准确地预测一场对战的赢家。</h4>
    <p>在 3,808 张开发票上，完整模型比全局排名多猜对 58 票，准确率从 62.95% 提高到 64.47%。这是在双方已知时的预测结果。</p>
    <h4>在用量相同的条件下，按题分配的收益仍有不确定性。</h4>
    <p>每千次请求预算 5 美元时，两种策略都把约 23% 的题交给 Pro，其余交给 R1。按题分配比随机分配的 DR 估计胜率高 <strong>1.32 个百分点</strong>，95% 区间为 [−0.62, 3.18]。区间包含零，现有投票还不足以确认这一收益。相对单用 R1 的 3.09 点提升还包含每千次多花 2.97 美元的影响。</p>
    <h4>怎样更有把握地验证小幅收益？</h4>
    <p>若真实增益为 1 个百分点，模拟中按 Arena 配对的 DR 检出率只有 17.46%。让目标模型参加每一场对战，并优先采集两种策略分歧较大的题，检出率为 86.48%。这是相同票数下模拟出来的检出率，不是实际路由胜率。</p>
    <p>模型组合也会影响收益。预测互补性最高与最低两组的留出分配收益相差 3.50 点。选择部署组合时，先用互补性筛选有分配空间的候选，再核对同一预算下的绝对胜率。</p></section>"""

def render(fragments,refs,packed):
    assets=exhibits(fragments)
    titles={}
    counters={'t':0,'f':0,'附t':0,'附f':0}
    def take(key,extra=False):
        html=assets.pop(key)
        if key[:1] not in ('t','f'):
            return html
        prefix='附' if extra else ''
        counter=prefix+key[0]
        counters[counter]+=1
        num=str(counters[counter])
        if key[:1]=='t':
            html=re.sub(r'(<span class="tableNo">)表 \d+',lambda m:m[1]+prefix+'表 '+num,html)
        elif key[:1]=='f':
            html=re.sub(r'图 \d+',prefix+'图 '+num,html)
        return html

    toc=[]
    content=[intro()]
    phase=''
    n=0
    def end():
        if not phase:return
        assert phase in ('C','~'),phase
        content.append(('</div></details>' if phase=='~' else '</div></div>')+'</article>')
    for lineno,line in enumerate((HERE/'experiments.txt').read_text('utf8').splitlines(),1):
        if not line.strip():continue
        tag,val=line.split(' ',1)
        if tag in ('#','##'):
            end()
            phase=''
            key,short,title=val.split('|')
            if tag=='#':
                toc.append((key,short,[]))
                content.append(f'<section class="chapter" id="{key}"><div class="chapterNo">第 {len(toc):02d} 章　/　{short}</div><h2>{title}</h2></section>')
            else:
                n+=1
                items=toc[-1][2]
                num=f'{len(toc)}.{len(items)+1}'
                items.append((key,short,n))
                titles[key]=f'{num}　{short}'
                content.append(f'<article class="study" id="{key}"><h3><span>{num}</span>{title}</h3>')
        elif tag in LABELS:
            assert phase==dict(P='',M='P',R='M',C='R')[tag],(lineno,phase,tag)
            if phase:content.append('</div></div>')
            phase=tag
            kind=' conclusion' if tag=='C' else ''
            content.append(f'<div class="stage stage-{tag}{kind}"><h4>{LABELS[tag]}</h4><div>'+paragraph(val))
        elif tag=='+':
            assert phase in ('M','R','~')
            content.append(paragraph(val))
        elif tag=='@':
            assert phase in ('M','R','~')
            for item in val.split():content.append(take(item,extra=phase=='~'))
        elif tag=='~':
            assert phase=='C'
            phase='~'
            content.append('</div></div><details class="extra"><summary>'+escape(val)+'</summary><div class="addenda">')
        else:raise ValueError((lineno,tag))
    end()
    content.append(closing())
    content.append(glossary())
    toc.append(('reference','数据与复现',[]))
    content.append('<section class="chapter" id="reference"><div class="chapterNo">第 08 章</div><h2>数据来源与复现参数</h2></section><div id="sources">')
    content.append(next(f for f in fragments if f.startswith('<p>数据源为 ')))
    content.append('<p>开篇的 Pro 实测胜率取自第 5.4 节同期样本。按两侧模型身份合并胜负，逐票计数。可在 prompt_embedding 目录运行 <code>python report/check_rates.py</code> 核对出场、胜负和第 5.5 节的胜率分解。编程与写作两题仅用于演算。</p>')
    content.append('<p>表中的差值按未舍入的结果计算。除注明同时区间或模拟误差外，报告的区间均为逐项 95% 置信区间。重复比较开发集所得的结果用于方案探索。</p>')
    content.append(take('t78'))
    content.append('<details class="extra"><summary>25 款候选的完整版本、样本量和历史费用</summary><div class="addenda">'+take('t79',extra=True)+'</div></details>')
    content.append('<details class="extra"><summary>按小节查找实验脚本与结果表</summary><div class="addenda"><p>以下路径相对于 仓库根目录下的 prompt_embedding。运行 <code>python -s -B report/build.py</code> 可以用已有实验结果重新生成报告。</p><div class="sources">')
    shared={'accuracy':'bt','augment':'discovery','strength':'scale','anchors':'discovery','reconstruct':'redundancy','semantic':'models','mixture':'models','baseline':'models','difficulty':'review','direct':'coverage','difficultycheck':'passrate','topmodel':'matching','duel':'frontier','optimum':'adaptive'}
    for k,label in titles.items():
        files=refs[shared.get(k,k)][1]
        if k=='anchors':files='ten_dimensions/README.md · ten_dimensions/rubric.tsv · local/ten_dimensions/probe_cases.csv'
        content.append(f'<div><a href="#{k}">{label}</a><code>{escape(files)}</code></div>')
    content.append('</div></div></details></div><div class="end">Arena · LLM Router　 /　 <a href="#overview">返回研究目的 ↑</a></div>')
    assert not assets,list(assets)
    assert n==len(titles) and set(refs)<=titles.keys()
    return render_report(''.join(content),toc,packed)
