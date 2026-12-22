"""Continuous report layout and study rationale, independent of slide generation."""
from pathlib import Path
from html import escape
import random
HERE = Path(__file__).resolve().parent

CHAPTERS = {
 'data':('如何描述一道题需要的能力？','Arena 告诉我们用户在两份回答中更喜欢哪一份。要在生成回答前选模型，还需要描述用户究竟要求模型做什么。我们先检验现成标签，再从真实首问中归纳一套十维量表。'),
 'predict':('十维评分能否改善偏好预测？','先建立一个已经读过原文的基线。随后分别改变评分的质量、包含的信息和覆盖的题数，观察它们能否帮助模型更准确地预测下一张票。'),
 'judges':('有限的标注预算该花在哪里？','上一章扩大的是训练题的覆盖范围。这里先固定同一批 200 道题，改变评分次数、评审模型和聚合方法。确定评分方案后，再扩大到全部训练题。'),
 'calibration':('从题目难度到模型之间的分差','一道难题可能让两款模型同时失败，也可能只有其中一款能完成。我们先用可判对错的任务检查通过率，再用偏好票学习哪些题会拉大模型间的差距。'),
 'routing':('相同预算下，读题究竟能多赢多少？','先用模型预测计算预算能买到的表现，再用独立留出的用户投票重新估计。最后固定两款模型的调用比例，让两种策略只在“把哪道题交给谁”这一点上不同。'),
 'simulation':('现有投票能检出多小的收益？','前面的区间跨过了零。为了分清真实增益的大小和估计的精度，我们在现有问题上设定已知增益，模拟采票。先复现 Arena 的配对结构，再比较四种采票方案和自适应抽样。'),
 'pairs':('哪些模型组合更能从路由中获益？','回到真实投票。对于同一对模型，把有限的调用次数分给合适的题，与允许逐题任选、力求超过最强单模，是两个不同的目标。下面先推导两种收益，再验证全部 300 对组合。'),
 'reference':('数据与复现','正文中的损失和胜率差均使用未舍入结果计算。下列记录可用于核对样本、模型版本、随机数种子和每张结果表的来源。')
}

INTROS = {
 'cohort':'用户第一次发来的请求称为“首问”。同一句话可能出现在多场对战里。先按题面划分数据，可以避免同一道题既参与训练，又出现在评价中。',
 'bt':'例如，调试一段程序和改写一封邮件都可能满足五项要求。若只提供总分，两道题对模型选择的影响就完全相同。我们把总分和拆开的标签放进同一个胜负模型，检验保留细分信息的价值。',
 'scale':'“回答里可以顺手举例”和“每段都必须给一个例子”都涉及输出要求，强度却不同。我们先检验评分能否复现，再用已有等级标签检查多保留几档是否改善预测。',
 'discovery':'我们从两条路径选择维度。一条检验已有标签能补充多少预测信息，另一条隐去候选清单，直接从任务中归纳需要完成的动作。',
 'redundancy':'推理和澄清需求可能经常一同出现。若两项总能互相推断，保留一项就足够。下面分别检查排序是否相关、核心题是否重合，以及其余九项能否预测第十项。',
 'models':'十维评分只覆盖少量题，用户的新请求也没有事先评分。因此需要先训练一个从文本估算十维分数的模型，再把估分交给预测胜负的模型。两步使用不同的监督信号。',
 'review':'99 道完整评分对已有文本基线的帮助很小。我们分别检验两种可能的原因。第一，同一维度的评分存在分歧。第二，必要性相同的任务可能难度悬殊。',
 'coverage':'100 题实验的差值很小。扩大样本后，估计题目需求和估计模型实力这两步都可能变准。为分开这两种影响，我们做了两组对照。',
 'repeats':'同一评审每次能否打出相近的分数？不同评审平均之后能否更好地预测人类投票？前者由评分的一致性检验，后者由偏好模型的开发集损失检验。',
 'families':'前三位评审来自同一系列，可能共享评分习惯。我们把相同的题和量表交给不同系列的模型，观察平均多轮之后还能减少多少分歧。',
 'aggregate':'一位评审的 3 分可能已经很高，另一位评审却经常打 4 分。直接平均保留分差，百分位排名更看重同一位评审把哪些题排在前面。',
 'learning':'200 题上，评审之间更一致并没有带来同等幅度的预测改善。我们把评分机会用于更多首问，检查直接均值和百分位的差异会不会随样本量扩大。',
 'passrate':'难度可以由评审预估，也可以用一组模型实际完成任务的比例来定义。现有投票给出了两份回答的相对顺序。能否借助已有回答，得到可验证的绝对难度？',
 'scalar':'大多数首问只有一场对战，难以逐题估计通过率。我们让需求相似的题共享一个函数，直接从已知胜负学习这道题的模型分差应该放大还是缩小。',
 'axes':'整体乘数改变概率，却始终保留原先的第一名。如果编程和讲解的相对重要性会随题变化，分开调节这两项就有可能改变模型排名。',
 'matching':'现在可以把所有步骤连起来。我们分别问两个问题。给定实际参赛双方，路由器多猜对了多少票？若能从全部 52 款中任选，路由器有多少次会放弃全局第一？',
 'frontier':'比较按题选模和固定单模时，差异可能同时来自更好地使用预算和更好地匹配题目。加入一种不读题的随机混合策略，就能估计预算分配本身带来的改善。',
 'support':'在评价一条新路由规则时，历史记录中恰好出现两条规则各自想选的模型，才有直接对照。我们先数这样的票，再对匹配到的部分做一次打乱题目的检查。',
 'ope':'直接对战太少，但每款模型都和其他对手交过手。我们把评价目标统一为“当对手从其余 24 款模型中等概率抽取时，用户更喜欢所选模型的概率”。这样，同一模型对不同对手的票都能用于估计。',
 'quota':'自由选模同时改变了用谁、各用多少和分给哪些题。要单独估计最后一项的价值，我们保留随机混合策略的模型清单和用量，只把高价模型优先分给预测收益最大的请求。',
 'loss':'预测每场对战的胜率，和找出最值得升级的 23% 请求，需要的排序可能不同。我们用同一套十维输入，把训练目标从预测胜负改为直接学习升级顺序或分配价值。',
 'features':'十维分数便于解释，却可能遗漏题目的具体内容。我们把训练目标恢复为对数损失，分别使用十维需求、全文语义及二者拼接，检查模型是否因此把同样的额度用得更好。',
 'compare':'这里将不同阶段的估计放在一起。先固定同一档预算和估计方法看各策略的差，再对照候选池、评价样本和随机基准如何变化。',
 'power':'如果知道真实增益就是 1 个百分点，重复采集同样多的投票，有多少次能把这个增益与零区分开？这就是检验功效，也称检出率。',
 'pairing':'两条规则只在 R1 和 Pro 的调用上有差异。一场两者都未出场的对战，对估计这项差异能提供的信息很少。我们固定投票总数，依次改变哪两款模型出场和优先问哪些题。',
 'adaptive':'最有信息的投票通常来自两种策略分配差异大、而且胜负难猜的对战。先求出知道真实胜率时的最优分布，再检验根据已收集的投票逐轮调整能接近它多少。',
 'theory':'即使 A 在每一类题上都比 B 强，只要 A 的领先幅度随题目改变，有限的 A 调用次数就值得仔细分配。下面把这个直觉写成可计算的量。',
 'heat':'每一对模型都可以计算两个数。右上角回答“同样的使用次数，换一种分配能多赢多少”，左下角回答“逐题任选时，能否超过更强的一款”。',
 'evidence':'热图使用了路由器自己预测的胜率。为了检验这种排名是否对应用户偏好，我们保持分组规则不变，用每一折未参与拟合的票估计实际分配收益。',
 'choice':'一对模型内部可以有很大的重排空间，但它们的绝对表现可能仍低于另一款便宜的单模。最后一步把同预算下可选的其他方案放回比较。'
}

def allocation_demo():
    # Both patterns are illustrative. The reported estimates below use the full held-out sample.
    picks=set(random.Random(173).sample(range(100),23))
    def strip(title,chosen):
        dots=''.join('<i class="high"></i>' if i in chosen else '<i></i>' for i in range(100))
        return f'<div class="strip"><b>{title}</b><div class="dots" aria-hidden="true">{dots}</div><span>23 / 100</span></div>'
    return f"""<figure class="demo" aria-label="同样的 100 道题，两种策略都用 23 次 Pro">
      <div class="legend"><b>同样的模型用量，两种分配方式</b><span><i></i>DeepSeek R1</span><span><i class="high"></i>Gemini 2.5 Pro</span></div>
      {strip('随机分配',picks)}{strip('按题分配',set(range(77,100)))}
      <figcaption>分配示意　每个点代表一道题，越靠右，预计改用 Pro 的收益越大。两种策略都用 23 次 Pro，第二种把名额留给预计收益最高的题。</figcaption></figure>"""

def opening():
    return f"""<section id="overview" class="hero">
      <div class="overline"><i></i>ARENA HUMAN PREFERENCE　 /　 大语言模型路由实验报告</div>
      <h1>相同预算下，按题选模型能提高多少胜率？</h1>
      <p class="dek">每千次请求有 5 美元预算，约能用 772 次 DeepSeek R1 和 228 次 Gemini 2.5 Pro。如果先读题再决定把哪 228 道题交给 Pro，用户会更喜欢得到的回答吗？</p>
      {allocation_demo()}
      <p class="abstract"><b>主要结果</b>　在 9,362 张 Arena 人类偏好票上，随机分配和按题分配的估计胜率分别为 <strong>65.61%</strong> 和 <strong>66.93%</strong>。两者相差 <strong>+1.32 个百分点</strong>，95% 置信区间为 −0.62 至 +3.18，尚不能确定增益为正。</p>
      <p>这里的胜率是指，选中的模型与其余 24 款中随机抽取的一款对战时，用户选择它的概率。我们用五折交叉拟合和双重稳健估计（DR）计算这一结果。下文从如何给题目评分讲起，依次检验赢家预测、预算分配和评估精度。</p>
      <div class="jump"><a href="#learning">赢家预测结果</a><a href="#quota">固定用量的比较</a><a href="#power">检出率模拟</a><a href="#heat">模型互补性热图</a></div>
      </section>"""

def closing():
    return """<section id="findings" class="findings"><h2>研究结论</h2>
    <h4>读题可以改善偏好预测，主要信息来自哪里？</h4>
    <p>在 3,808 张开发票上，全局排名猜对 2,397 票，完整模型猜对 2,455 票，准确率提高 1.52 个百分点。对数损失从 0.645025 降至 0.634196。按本文引入特征的顺序，语义、标签、结构和整体实力差调节贡献约 81.7% 的降幅。多轮评分提高了一致性，对预测损失的改善较小。</p>
    <h4>按题选模的收益有多大？</h4>
    <p>每千次 5 美元时，允许改变用量的完整策略相对随机混合的 DR 增益为 −1.47 点。固定随机混合的用量后，完整模型和十维分配的估计增益分别为 +0.80 和 +1.32 点，三个区间均覆盖零。十维分配相对单用 R1 高 3.09 点，同时支出从 2.03 增至 5 美元。固定用量的 +1.32 点才单独衡量了题目分配的价值。</p>
    <h4>下一轮怎样更清楚地测量这种收益？</h4>
    <p>若真实增益为 1 点且生成机制符合本文模拟，9,362 票下 DR 检出率从 Arena 配对的 17.46% 升至候选优先的 72.13%，再优先采集两策略分歧大的题可达 86.48%。这给出了下一轮采票实验可直接检验的设计。</p>
    <p>在已观察的 300 对模型中，按预测互补性分组，最高组比最低组的平均 DR 分配收益高 3.50 点。选择部署组合时，可以先用互补性筛选有分配空间的模型对，再与同预算下表现最好的随机混合比较绝对胜率。</p></section>"""

NAV_NAMES=['样本与题面量表','偏好预测与难度','评审与标注规模','区分度与选模','同预算路由评估','采票模拟与功效','模型互补性','数据与复现']
CHAPTER_CODES={'overview':'1','data':'2','predict':'3','routing':'4','unrestricted':'5',
               'simulation':'A','pairs':'B'}

def navigation(toc):
    nav=[]
    for key,topic,parts in toc:
        if key=='simulation':
            nav.append('<a class="rootlink" href="#findings">研究结论</a>')
        if key=='reference':
            nav.append('<a class="rootlink" href="#definitions">指标与计算方法</a><a class="rootlink" href="#reference">数据与复现</a>')
            continue
        code=CHAPTER_CODES[key]
        number=code.zfill(2) if code.isdigit() else code
        parent=f'<a class="toplink" href="#{key}"><span>{number}</span>{escape(topic)}</a>'
        kids=''.join(f'<a href="#{sid}"><span>{code}.{j}</span>{escape(title)}</a>' for j,(sid,title,_) in enumerate(parts,1))
        nav.append(f'<div class="navgroup">{parent}<div class="children">{kids}</div></div>')
    return ''.join(nav)

def render_report(content,toc,packed):
    css=(HERE/'reading.css').read_text(encoding='utf8')+'\n'+(HERE/'narrative.css').read_text(encoding='utf8')
    css+='\n'+(HERE/'scroll.css').read_text(encoding='utf8')
    interactions=(HERE/'report.js').read_text(encoding='utf8')
    interactions=interactions[interactions.index('const modal='):]
    js=(HERE/'reading.js').read_text(encoding='utf8')
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>预算约束下的个性化大语言模型路由 · Arena 人类偏好实验</title>
    <style>{css}</style></head><body>
    <header><div class="bar">
     <a class="logo" href="#overview"><svg width="30" height="30" viewBox="0 0 30 30" fill="none" aria-hidden="true"><path d="M3 15H9C16 15 15 6 22 6H27M9 15C16 15 15 24 22 24H27" stroke="currentColor" stroke-width="2.3"/><path d="M22 2L27 6L22 10M22 20L27 24L22 28" stroke="currentColor" stroke-width="2.3"/></svg>LLM Router</a>
     <button id="menu" aria-controls="outline" aria-expanded="false">目录</button>
     <span id="place">实验报告</span><div class="tools"><button id="extras">展开全部细节</button>
     <button id="print">打印</button></div></div><div id="progress"></div></header>
    <div class="layout"><aside id="outline"><nav aria-label="报告目录"><div class="navtitle">目录</div>{navigation(toc)}</nav></aside>
     <main>{content}</main></div><div id="shade"></div>
    <dialog id="zoom" aria-label="放大图表"><div class="zoomtools"><b id="imageLabel"></b><button id="size">原图尺寸</button><button id="close">关闭</button></div><div class="viewbox"><img id="zoomImage" alt=""></div></dialog>
    <script>'use strict';const reportData={packed};const $=id=>document.getElementById(id);const all=s=>Array.from(document.querySelectorAll(s));
    {interactions}
    {js}
    </script></body></html>"""
