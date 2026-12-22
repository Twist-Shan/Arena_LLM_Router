"""Self-contained, slide-sized research narrative. Original study notes are the appendix."""
from html import escape
from pathlib import Path
import csv, re, json, math
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=HERE/'snapshot'
def rows(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def path(d,stroke,width=2,other=''):
    return f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" {other}/>'
def txt(x,y,s,c='#18233c',size=19,anchor='middle',weight=500):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-size="{size}" font-weight="{weight}">{escape(str(s))}</text>'
def circ(x,y,r,c):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
blue='#2347bf'
rust='#b84021'
ink='#151e32'
muted='#515d72'
rule='#d8dce1'
def vector(w,h,content,alt):
    return f'<svg role="img" aria-label="{escape(alt)}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{content}</svg>'
def route_map():
    s=txt(14,34,'同一批首问',muted,19,'start')+txt(536,34,'模型调用比例',muted,19,'end')
    for n in range(44):
        b=n<10
        col=blue if b else '#8091ab'
        y=70+n*7.9
        y2=105+n*3.7 if b else 266+(n-10)*2.75
        s+=path(f'M28 {y} C168 {y},185 {y2},364 {y2}',col,2.15 if b else 1.6)
        s+=circ(18,y,3.25,col)
    for y,model,pct,c in [(122,'Gemini 2.5 Pro','22.77%',blue),(311,'DeepSeek R1','77.23%',ink)]:
        s+=txt(382,y-16,model,c,20,'start',600)+txt(378,y+32,pct,c,43,'start',650)
    return vector(555,448,s,'分配示意，两种策略都将 22.77% 的请求交给 Gemini 2.5 Pro，77.23% 交给 DeepSeek R1。')
def plot(title,chart,caption):
    return '<figure class="plot"><div class="chartTitle">'+title+'</div>'+chart+'<figcaption>'+caption+'</figcaption></figure>'
def tab(head,rr,bold=-1,caption=''):
    cells=lambda row,t:''.join(f'<{t}>{e}</{t}>' for e in row)
    return '<div class="compact"><table><thead><tr>'+cells(head.split('|'),'th')+'</tr></thead><tbody>'+''.join('<tr'+(' class="focus"' if i==bold else '')+'>'+cells(r,'td')+'</tr>' for i,r in enumerate(rr))+'</tbody></table></div>'+('<div class="note">'+caption+'</div>' if caption else '')
def note(label,desc):
    return f'<div class="point"><div class="pointName">{label}</div><p>{desc}</p></div>'
def stat(number,label):
    return f'<div class="spot"><div class="stat">{number}</div><div>{label}</div></div>'
def duo(a,b,cls=''):
    return f'<div class="duo {cls}"><div>{a}</div><div class="explain">{b}</div></div>'
def formula(s):
    return '<div class="math">'+s+'</div>'
def bars(labels,values,maximum,unit='',digits=1,colors=None):
    left=180;right=644
    h=58*len(labels)+59
    s=''
    for j in range(5):
        x=left+(right-left)*j/4
        s+=path(f'M{x} 10V{h-43}',rule,1.4)
        s+=txt(x,h-13,f'{maximum*j/4:g}'+unit,muted,19)
    for j,(name,v) in enumerate(zip(labels,values)):
        y=37+j*58
        end=left+v/maximum*(right-left)
        col=colors[j] if colors else blue
        s+=txt(left-17,y+6,name,ink,21,'end')
        s+=path(f'M{left} {y}H{end}',col,22)
        s+=txt(end+12,y+7,f'{v:.{digits}f}'+unit,col,22,'start',650)
    return vector(742,h,s,'；'.join(f'{k} {v}{unit}' for k,v in zip(labels,values)))
def linechart(xs,ys,low,high,yticks,labels,kind):
    isloss=kind=='loss'
    logx=kind in ('loss','budget')
    left=109 if isloss else 75
    right=687
    lo,hi=(math.log10(xs[0]),math.log10(xs[-1])) if logx else (xs[0],xs[-1])
    X=lambda n:left+((math.log10(n) if logx else n)-lo)/(hi-lo)*(right-left)
    Y=lambda n:302-(n-low)/(high-low)*235
    s=''
    for t in yticks:
        y=Y(t); s+=path(f'M{left} {y}H{right}',rule,1.3)
        s+=txt(left-12,y+6,f'{t:.4f}' if isloss else f'{int(t)}%',muted,21,'end')
    for t,k in labels:
        align='start' if isloss and t==xs[-1] else 'end' if kind=='budget' and t==10 else 'middle'
        s+=txt(X(t),333,k,muted,21,align)
    for j,(label,data,col) in enumerate(ys):
        x0=left+j*(195 if logx else 148)
        s+=path(f'M{x0} 24h31',col,4,'stroke-dasharray="7 4"' if j else '')
        s+=txt(x0+40,31,label,col,23,'start',600)
        coords=[(X(x),Y(v)) for x,v in zip(xs,data)]
        s+=path('M'+' L'.join(f'{a:.2f} {b:.2f}' for a,b in coords),col,3.4,'stroke-dasharray="8 5"' if j else '')
        for x,y in coords:s+=circ(x,y,5.2,col)+circ(x,y,2,'white')
    if isloss:
        i=xs.index(20000);s+=txt(X(xs[i])-11,Y(ys[0][1][i])+31,'0.634710',blue,21,'end',650)+path(f'M{X(xs[i])-9} {Y(ys[0][1][i])+18}l7 -12',blue,1.2)
    elif kind=='budget':
        i=xs.index(5);s+=txt(X(5),Y(ys[0][1][i])-20,'66.93%',blue,21,'middle',650)
    else:
        s+=txt(X(1)-6,Y(ys[0][1][2])-26,'17.46%',blue,21,'end',650)+path(f'M{X(1)-6} {Y(ys[0][1][2])-21}l5 14',blue,1.2)
    return vector(745,347,s,'；'.join(label+' '+', '.join(f'{v:.6f}' for v in data) for label,data,col in ys))
def dotplot(entries,limits,axis,emph=0):
    x0,x1=177,505
    X=lambda n:x0+(n-limits[0])/(limits[1]-limits[0])*(x1-x0)
    h=len(entries)*52+69; s=txt(632,19,'增益及 95% 区间',muted,18)
    for t in axis:
        x=X(t)
        s+=path(f'M{x} 29V{h-35}',ink if t==0 else rule,1.6 if t==0 else 1.2)
        s+=txt(x,h-10,str(t).replace('-','−'),muted,18)
    for j,(name,v,a,b) in enumerate(entries):
        y=54+52*j;col=blue if j==emph else '#53677f'
        s+=txt(0,y+7,name,col,20,'start',650 if j==emph else 500)
        s+=path(f'M{X(a)} {y}H{X(b)}M{X(a)} {y-7}v14M{X(b)} {y-7}v14',col,2.7)
        s+=circ(X(v),y,7,col)
        s+=txt(527,y+6,(f'{v:+.2f}  [{a:.2f}, {b:.2f}]').replace('-','−'),col,18,'start',650 if j==emph else 500)
    return vector(752,h,s,'；'.join(str(r) for r in entries))
def get_entry(src,method,label):
    found=[r for r in rows(src) if float(r['budget'])==5 and r['estimator']=='dr' and
           r.get('method',r.get('policy',''))==method and r.get('baseline','random')=='random' and r.get('family','primary')=='primary']
    assert len(found)==1
    r=found[0]
    return (label,float(r.get('gain_pp',r.get('change_pp',r.get('value')))),float(r['low']),float(r['high']))
def rating_grid():
    names=['题面外知识','分析与推理','数学推导','编程实现','材料处理','讲解与受众','创意文风','输出约束','资料核实','意图澄清']
    return '<div class="dimensionList">'+''.join(f'<div><b>{code}</b>{label}</div>' for code,label in zip('KRMIFEGCVQ',names))+'</div>'
pages=[]
def page(key,section,short,title,setup,content,conclusion,refs):
    pages.append(dict(key=key,section=section,short=short,title=title,setup=setup,content=content,conclusion=conclusion,refs=refs.split()))
def cover():
    pages.append(dict(key='overview',section='研究摘要',short='问题与核心结果',refs=['compare','quota','cohort'],content=f"""
    <div class="coverBody"><div><div class="leadmark">ARENA　 /　 大语言模型路由实验</div>
    <h1>预算相同，<br>按题选模型能<br><em>提高胜率吗？</em></h1>
    <p>每千次请求的预算为 5 美元。固定两款模型的调用次数，用 Arena 的人类投票比较随机分配和按题分配。</p>
    </div><figure class="map">{route_map()}<figcaption>线条示意请求的去向。两种策略的平均调用比例相同。</figcaption></figure></div>
    <div class="summaryline"><b>主要结果</b><span>随机分配的估计胜率为 <strong>65.61%</strong>，按题分配为 <strong>66.93%</strong>，相差 <strong>+1.32 个百分点</strong>。95% 置信区间为 −0.62 至 +3.18 个百分点，现有数据还不能确定增益为正。</span></div>"""))
cover()
page('design','研究设计','一张票能回答什么','从预测两款模型的胜负，到决定每道题交给谁',
'用户先提出请求，再比较两个匿名回答。我们只把请求交给路由器，保留用户的选择作为评价依据。',
duo('<div class="chartTitle">Arena 偏好数据如何用于实验</div>'+tab('数据范围|首问数|投票数',[
['符合筛选条件','37,232','39,095'],['训练集','29,951','31,456'],['开发集','3,610','3,808'],['保留测试集','3,671','3,831']],2,
'从 135,634 场中筛选中英文、单轮纯文字且有明确胜负的首次投票。相同首问始终分在同一集合。'),
note('第一步　预测偏好','给定题目和出场双方，预测哪款更可能获胜。用开发集的 3,808 张票检查。')+
note('第二步　评价路由','从候选池中选一款。用训练集中同一时期的 9,362 张票，分五折估计所选模型面对其余候选的平均胜率。')),
'一次投票只观察两款模型。我们先验证读题能否帮助预测，再评价按题分配的收益。','cohort matching ope')
page('tags','题面表示','从总分到分项','同样是高要求，写代码和改文章需要的能力不同',
'对 52 款模型拟合成对胜率。保持训练票与开发票不变，依次提供模型身份、题目总分和各项标签。',
duo(tab('输入信息|对数损失 ↓|猜对赢家',[
['只有模型身份','0.64502','62.95%'],['加 Arena 总分','0.64361','63.08%'],['分别输入七项','0.64125','63.84%'],['再加三项标签','0.64054','63.71%']],2,
'Arena 七项记录目标明确度、领域知识、复杂度、问题求解、创意、技术精度和现实应用。三项补充为数学、创意写作、指令遵循。'),
note('对数损失如何读','给实际赢家的概率为 p，单票损失是 −ln p。平均越低越好。给赢家 90% 和 51% 的概率都算猜对，损失分别是 0.105 和 0.673。')+
note('为什么准确率变化小','加入七项后，3,808 票中只有 240 票换了预测赢家。其余票仍可通过改善概率降低损失。')),
'把七项分别输入，比只看总分降低了 0.00236 的对数损失。下一步要确定哪些能力值得单独评分。','bt scale discovery')
page('dimensions','题面表示','十项需求如何确定','先读 100 道真实首问，再确定十项能力需求',
'从训练集随机抽取 100 道不同首问。三个独立 AI 会话各自描述完成任务需要的动作，再由第四个会话合并为 30 类。',
duo('<div class="chartTitle">十项需求独立给分，每项 0 至 4 分</div>'+rating_grid()+
'<div class="note">0 表示无关，2 表示影响完成质量，4 表示缺少这项能力就无法完成任务。信息不足记为缺失。各项都可以是 4 分。</div>',
note('从自拟的七项扩到十项','先把数学从推理中拆出。开放归纳又发现 15 题需要核实资料，13 题需要澄清意图，于是补上最后两项。')+
note('如何检查重叠','把 3 分及以上视为核心需求。推理与澄清的等级相关为 0.56，但至少一项为核心的 52 题中，只有 9 题两项都核心。')),
'十个分数描述任务需要什么。评审只看首问，候选模型在这些任务上的表现由人类投票学习。','discovery redundancy scale')
page('base','偏好预测','共同基线','已有文本和标签后，十维评分还能增加多少信息？',
'在相同的 31,456 张训练票上拟合偏好模型。逐步增加输入，始终在同一组 3,808 张开发票上计算平均对数损失。',
duo(tab('累计加入的题面信息|开发集损失 ↓',[
['只看模型身份','0.645025'],['短文本语义向量','0.642539'],['再加 Arena 标签','0.639309'],['再加长度、代码等结构','0.637370'],['再按题目调整整体实力差','0.636174']],4),
note('怎样预测胜负','为每款模型学习一个基础分和一组题面系数。两款模型的分差越大，领先方的预测胜率越高。')+
note('十维分数怎样用于新题','用已有评分训练文本到十维分数的预测器。新题只需输入文字。训练题预测自身分数时，排除该题的直接评分。')),
'后续扩标统一与 0.636174 比较。这条基线已经使用了语义、标签和结构，新增十维需要提供额外信息。','models review')
page('difficulty','偏好预测','必要性与难度','编程同样重要，写示例和排查死锁的难度不同',
'给同一道题的每项能力分别标注必要性 N 和操作难度 D。每项除以 4 后，比较仅用 N、对应分数相乘、两组分数拼接。',
duo('<div class="chartTitle">固定偏好票数，只增加有直接评分的训练题</div>'+tab('标注题数|必要性|相乘|拼接',[
['500','0.635777','0.635592','0.635585'],['1,000','0.635825','0.635618','0.635676'],['5,000','0.634889','0.635141','0.634945']],2,
'表内为开发集对数损失，越低越好。这里由一位 AI 单轮评分，基于这些标签为其余题目推算分数。'),
note('例子','写一个最简请求示例和排查多线程死锁，都可以把编程必要性评为 4。若难度分别是 1 和 4，相乘后得 0.25 和 1。')+
note('重复核对','最初 100 题逐题留出时，拼接比仅用必要性低 0.000547。扩至 5,000 题后，仅用必要性略低。')),
'不同样本量下，加入难度的收益方向会变。后续固定十维必要性，单独考察评审和题目数量。','review coverage passrate')

page('judges','偏好预测','重复评分与跨模型一致性','多轮评分提高了一致性，偏好预测改善很小',
'固定 200 道训练首问。先让三个同系列模型各评三轮，再换成八个不同系列的模型，每个评五轮。评审看不到回答和选票。',
duo('<div class="chartTitle">八个评审给同一批题打分</div>'+tab('每家评分次数|一致性 κ ↑|开发集损失 ↓',[
['一次','0.770','0.636499'],['三次均值','0.811','0.636479'],['五次均值','0.823','0.636475']],2,
'先在每家内部取均分，再跨评审等权平均。κ 用同题分差的平方衡量分歧，并扣除随机配对产生的一致性。越接近 1 越一致。'),
note('同系列也有相同趋势','三位评审的跨模型 κ 从 0.696 升至 0.775。九份均分相对一次评分的平均损失只降低 0.000092。')+
note('怎样汇总评分','八家五轮评分再比较直接平均、标准化、百分位排名与潜变量校准。排名法比直接均值低 0.000035，区间包含零。')),
'从一轮增至五轮，损失仅降低 0.0000234。下一步改为每题只评一轮，以覆盖更多新题。','repeats families aggregate')
curve=rows('panel_all/curve')
chart=linechart([int(r['n']) for r in curve],[(s,[float(r[k]) for r in curve],col) for s,k,col in [('直接均值','raw',blue),('百分位均值','rank',rust)]],.63445,.6368,[.6345,.635,.6355,.636,.6365],[(100,'100'),(500,'500'),(2000,'2千'),(5000,'5千'),(10000,'1万'),(20000,'2万'),(29951,'全量')],'loss')
page('labels','偏好预测','全量学习曲线','三家评审各打一次分，标注两万题时预测损失最低',
'DeepSeek、Qwen 和 GLM 各评一次。按固定顺序逐步扩大标注量，仍使用全部 31,456 张训练票拟合偏好模型。',
duo(plot('标注覆盖量与开发集对数损失',chart,'横轴为已评分训练题数，对数刻度。纵轴为 3,808 张开发票的平均损失，越低越好。蓝线直接平均，橙色虚线先在各评审内部转成百分位再平均。'),
tab('题数|直接均值|百分位',[ [f"{int(r['n']):,}",f"{float(r['raw']):.6f}",f"{float(r['rank']):.6f}"] for r in curve[-4:]],2)+
'<div class="note">全量下，直接均值比百分位均值的损失低 0.000155，差值的置信区间包含零。</div>','wide'),
'全量直接均值比原基线低 0.001299，差值的 95% 区间包含零。后续统一使用全量直接均值。','learning aggregate')
page('pass','偏好预测','绝对难度与相对偏好','两份回答都答对时，用户依然可以投出一张胜负票',
'为检验通过率能否刻画难度，选出 68 道要求数出单词中字母 r 个数的训练题。逐份读取最终答案，由程序核对 170 份回答。',
duo(plot('85 场有明确赢家的真实对战',bars(['两边都答对','仅一边答对','两边都答错'],[40,43,2],48,digits=0,colors=['#71849e',blue,'#71849e']),
'横轴为实际对战场数，纵轴为两份回答的正确情况。蓝色是能直接区分正确与错误的对战，其中 42 场人类选择了正确答案。'),
note('如何计算难度','先按题计算通过率，即正确份数除以有效回答数。难度取 1 减通过率，再对题目等权平均。')+
note('两种拼写的结果','标准拼写组通过率为 78.1%，改写组为 63.2%。两组使用的题目和作答模型也有差异。')),
'绝对难度需要逐份判定正误。对更广泛的开放题，可以直接从偏好票学习模型之间的分差如何随题目变化。','passrate review')
page('calibrate','偏好预测','整体与逐维区分度','统一调节分差只影响胜率，分项调节还能改变排名',
'固定原偏好模型，再用人类投票学习调节分差的系数。先给一道题的所有模型分差乘同一个正数，再允许十项能力各有一个系数。',
duo(tab('分差调节方式|开发集损失 ↓|改选题数',[
['全量必要性基线','0.634876','—'],['整体乘数','0.634435','0'],['整体＋逐维乘数','0.634196','245'],['整体＋十个固定权重','0.634175','132']],2,
'在 3,610 道开发题上对比首选与原排名。固定逐维权重和随题变化权重的损失差仅 0.000021。'),
note('整体区分度','把分差从 1 缩小到 0.5，预测胜率由 73.1% 变成 62.2%。胜率更接近一半，领先者仍然相同。')+
note('逐维区分度','分别调节编程、知识等维度的贡献，模型次序可以改变。245 道改选题中，有 196 道改选了原第二名。')),
'逐维调节改变了 6.79% 的首选。要评价选模是否更好，接下来用真实赢家检查预测并统计实际对战覆盖。','scalar axes')
page('matching','偏好预测','预测赢家与实际选模','已知对战双方时，读题后多预测对了 58 张票',
'在同一批 3,808 张开发票上比较全局排名和完整路由器。完整路由器使用文本、标签、结构、十维需求与区分度。',
duo(tab('决策方式|猜对票数|准确率|对数损失 ↓',[
['全局排名','2,397','62.95%','0.645025'],['按题判断','2,455','64.47%','0.634196']],1)+
'<div class="calc">412 张预测不同的票中，读题后改对 <b>235</b> 张，新增错误 <b>177</b> 张。准确率净增 <b>1.52 个百分点</b>，95% 区间为 0.47 至 2.54。</div>',
note('若允许从 52 款中任选','3,610 道首问中，路由器有 925 次改选其他模型。其余 74.38% 仍首选全局第一 Gemini 2.5 Pro。')+
note('能直接对照的有几道','925 道改选题里，只有 2 道恰好记录了新旧首选的直接对战。')),
'读题改善了真实对战中的赢家预测。自由选模涉及大量未出现的对战，评估时需要利用其他对手提供的信息。','matching support')
page('budget','预算路由','三种等预算策略','预算限制下，混合使用模型本身就可能带来收益',
'以每千次请求 5 美元为例。在 3,610 道开发题中，从 39 款有历史价格的模型里选择。先用路由器的预测胜率计算三种方案。',
duo(tab('策略|如何使用预算|预测胜率',[
['固定单模','始终使用 R1','63.20%'],['随机混合','按固定比例随机分配','65.02%'],['按题选择','优先升级收益大的题','68.27%']],2,
'每个模型都对完整池中其余 51 款计算平均预测胜率。成本依据历史单价和训练集平均可见长度，不含延迟与隐藏推理费用。'),
stat('+3.24','个百分点，按题选择相对随机混合的预测增益，按未舍入值计算')+
note('为什么要设随机对照','仅把预算分给不同价位的模型，预测胜率就比固定 R1 高出 1.82 点。随机混合让我们单独比较读题带来的增量。')),
'这一步由同一个模型选方案并打分。接下来固定同期候选，使用没有参与当前折训练的人类投票重新评价。','frontier support')
page('method','预算路由','五折人类偏好评估','怎样用零散对战，估计一套策略的平均胜率？',
'把范围缩到同时活跃且有价格的 25 款模型。2025 年 5 月 29 日至 7 月 24 日，共 9,200 道首问、9,362 张票，覆盖全部 300 对。',
duo('<div class="steps">'+''.join(f'<div><i>{n}</i><div><b>{t}</b><p>{x}</p></div></div>' for n,t,x in [
('1','按首问分成五折','同题的全部票在同一折。四折拟合策略和评估模型，剩余一折只用于检验。'),
('2','对每款模型使用相同的对手分布','假设从其余 24 款中等概率抽一款对战，计算人类更偏好所选模型的概率。'),
('3','先按题，再跨题平均','同题多票先取平均。五折轮换后，对 9,200 道首问等权汇总。')])+'</div>',
note('IPS　按出现概率加权','历史上少出现的配对得到更高权重。配对概率由其他四折的周次、语言和任务标签等估计。')+
note('DR　用投票修正预测','先预测每款模型的平均胜率。对实际出场的模型，再用加权的“真实胜负减预测胜率”修正。')),
'两种方法估计同一目标。下文以 DR 为主，用 IPS 作对照。区间反映给定已训练模型时的抽样波动。','ope support')
page('validation','预算路由','预测与人类投票的差距','同一套策略，换成人类投票评分后结果如何？',
'固定 25 款候选和每千次 5 美元的预算上限。每折先确定三种策略，再对同一批题分别用路由器预测和留出投票评分。',
duo('<div class="chartTitle">相同策略的两种胜率估计</div>'+tab('策略|路由器预测|人类投票 DR',[
['固定单模','64.18%','61.70%'],['随机混合','65.91%','65.61%'],['按题自由选模','68.32%','64.14%'],['按题减随机','+2.40 点','−1.47 点']],3,
'各列都以其余 24 款为均匀对手。差值用未四舍五入的胜率计算。固定单模的实际平均支出为每千次 2.40 美元。'),
note('为什么两列可能不同','自由选模会优先挑预测胜率最高的模型。如果某些题的胜率被高估，这些模型也更容易被选中。')+
note('投票能说明多少','按题减随机的 DR 增益为 −1.47 个百分点，95% 区间为 −5.17 至 +2.22。改变模型用量和改变题目分配都会影响这个差值。')),
'自由选模的预测优势没有在留出投票中重现。为单独测量读题的价值，下一步让两种策略使用完全相同的模型配额。','ope quota compare')
def quota_data():
    return [get_entry('ope/contrasts','','自由分配'),get_entry('assignment/gains','full','固定用量·完整'),get_entry('assignment/gains','ten','固定用量·十维')]
page('fixed','预算路由','固定用量后的收益','保持调用比例不变，按题分配能多赢多少？',
'每千次 5 美元时，随机混合平均把 772 道题交给 DeepSeek R1，228 道交给 Gemini 2.5 Pro。按题分配把这 228 个名额留给预计最受益的题。',
duo(plot('与同预算随机混合相比，按题分配多赢多少？',dotplot(quota_data(),(-6,4),[-6,-4,-2,0,2,4],2),
'横轴是 DR 胜率差，单位为百分点。点为估计，线为逐点 95% 区间。第一行允许改变模型占比，后两行锁定占比。蓝色只用十维需求分配。'),
stat('+1.32','个百分点　95% 区间 [−0.62, 3.18]')+
note('同配额十维路由','DR 胜率从 65.61% 提高到 66.93%。IPS 的增益为 +3.68 点，区间 [−0.25, 6.88]。两种估计的区间都覆盖零。'),'wide'),
'固定调用比例后，十维分配的估计增益为正。区间仍包含零，下一步检查换训练目标或输入能否改善分配。','quota ope compare')

comparisons=[get_entry('assignment/gains','ten','十维 · 对数损失'),get_entry('objectives/gains','ranking','十维 · 排序损失'),get_entry('objectives/gains','policy','十维 · 策略价值'),get_entry('representations/gains','semantic','全文 · 对数损失'),get_entry('representations/gains','concat','拼接 · 对数损失')]
page('training','预算路由','目标与输入的对照','换训练目标或题面表示，哪种分配效果更好？',
'固定 5 美元预算、五折和两款模型的调用比例。先固定十维输入，对照三种训练目标。再固定对数损失，对照三种题面表示。',
duo(plot('五种方案相对同配额随机分配的 DR 增益',dotplot(comparisons,(-4,4),[-4,-2,0,2,4]),
'前三行比较训练目标，第一、四、五行比较输入。横轴为胜率差（百分点），点和横线为估计值与逐点 95% 区间。蓝色是两项实验共享的基线。'),
note('训练目标改变了什么','对数损失预测赢家概率，排序损失学习哪些题更值得升级，策略价值直接优化固定额度下的平均收益。')+
note('预测和分配为何不同','十维与全文拼接后，同期预测损失从 0.637817 降到 0.637139。路由还要把升级额度排给最合适的题。'),'wide'),
'5 美元档下，五种方案相对随机的增益区间均覆盖零。下面用十维和对数损失的组合，检查结果是否随预算改变。','loss features compare')
def budget_figure():
    data=rows('assignment/budgets')
    by_policy={p:sorted((r for r in data if r['estimator']=='dr' and r['policy']==p),key=lambda r:float(r['budget'])) for p in ('ten','random')}
    xs=[float(r['budget']) for r in by_policy['ten']]
    assert len(xs)==10 and xs==[float(r['budget']) for r in by_policy['random']]
    ys=[(label,[100*float(r['value']) for r in by_policy[p]],color) for label,p,color in [('十维分配','ten',blue),('随机混合','random',rust)]]
    return linechart(xs,ys,54,74,[55,60,65,70],[(v,f'{v:g}') for v in [.25,.5,1,2,3,5,7,10,12,16]],'budget')
page('budgets','预算路由','十档预算的结果','预算增加时，两种策略的平均胜率都随之上升',
'在每千次 0.25 至 16 美元之间选择十档预算。每档先确定随机混合的模型与比例，再用十维需求重新分配同一批请求。',
duo(plot('五折留出投票估计的成本与胜率',budget_figure(),
'横轴为每千次请求的预算上限（美元，对数刻度），纵轴为 DR 胜率。每个点代表一档预算。两条线在同一预算下的高度差就是分配增益。'),
note('分配收益会随预算改变','在 3、5、10 美元三档，按题分配分别高 0.63 点、高 1.32 点和低 0.83 点。')+
note('为什么最后两条线重合','16 美元已足够让所有请求都用 Pro。两种策略的实际成本均为 15.06 美元，胜率均为 71.62%。'),'wide'),
'校正多重比较后，各档 DR 增益的 95% 置信区间都包含零。现有投票能否识别 1 个百分点的真实收益？','quota compare ope')
powers=rows('power/main')
xs=[0,.5,1,2,3,5]
pc=linechart(xs,[(est.upper(),[next(float(t['power'])*100 for t in powers if t['scenario']=='context' and float(t['target'])==x and t['method']==est and float(t['cap'])==5) for x in xs],c) for est,c in [('dr',blue),('ips',rust)]],0,100,[0,20,40,60,80,100],[(v,str(v)) for v in xs],'power')
page('detection','统计功效','能否检出一个百分点','真实增益为 1 个百分点时，DR 的检出率只有 17.46%',
'保留 Arena 的题目和配对结构，固定 5 美元的路由规则。设六档真实增益，每档模拟 10,000 次，每次生成 9,362 张票。',
duo(plot('真实收益越大，越容易把它与零区分开',pc,
'横轴为预设真实增益（百分点），纵轴为 95% 区间排除零的模拟比例。蓝色为 DR，橙色为 IPS。零增益处为误报率。相邻实测点间以直线连接。'),
stat('17.46%','真实增益为 1 点时，DR 的检出率。相同设定下 IPS 为 8.45%。')+
note('多大增益才容易发现','把 80% 检出率作为门槛，DR 需要约 2.64 点，IPS 需要约 4.77 点。门槛由更细的模拟网格插值得到。'),'wide'),
'当前票量下，1 点收益经常被抽样波动掩盖。接下来保持票数不变，检验改变对战安排能否提高检出率。','power pairing')
page('sampling','统计功效','抽哪些题、比哪些模型','让目标模型更多出场，检出率从 17% 提高到 72%',
'继续设真实收益为 1 个百分点，每次仍生成 9,362 张票。改变哪两款模型出场，再改变优先抽哪些问题。',
duo(plot('相同票数下的 DR 检出率',bars(['全池均匀','Arena 配对','候选优先','再优先抽分歧题'],[16.34,17.46,72.13,86.48],100,'%',2,['#8290a7','#8290a7',blue,blue]),
'横轴为检出率，越高越好。纵轴为四种采票方式。灰色允许对战双方都与路由目标无关，蓝色每场至少有一款目标模型。'),
note('候选优先','每场先从 R1 和 Pro 中随机选一款，再随机选对手。涉及目标模型的票数从约 2,182 增至 9,362。')+
note('分歧优先','优先抽按题策略与随机策略调用 Pro 的概率差更大的题。按实际抽样概率加权，还原原题集的等权结果。')),
'把目标模型放进对战带来的变化最大。再优先抽分歧题，检出率达到 86.48%。这些数字来自指定真值的模拟。','pairing power')
page('adaptive','统计功效','自适应抽样的边际收益','优先抽分歧题后，逐轮更新概率还能改善多少？',
'保留同一批题与固定策略。比较只看策略分歧、再参考预测胜率、五轮更新，以及事先知道真实胜率的最优抽样。',
duo(tab('抽样方法|DR 方差 ↓|检出率 ↑',[
['分歧优先','0.10548','86.777%'],['按预测固定概率','0.10383','87.405%'],['五轮自适应更新','0.10384','87.323%'],['理论最优','0.10365','87.395%']],2,
'真实收益为 1 点，重复 100,000 次。方差单位为百分点平方。本轮按分轮方差计算区间，前一轮用重抽样区间，所以基准检出率略有变化。'),
note('最优抽样看两个因素','第一，两个策略在该题上的调用概率相差多少。第二，该对战的胜负有多难预测。两项都高时，预计一票能提供更多信息。')+
note('五轮怎样更新','第一轮用已有预测，后续按各组实际预测误差调整抽样概率。保留 5% 的初始分布。')),
'五轮更新相对分歧优先仅提高 0.546 个百分点的检出率。在本次模拟中，进一步优化抽样的空间已经较小。','adaptive pairing')
page('meaning','模型互补性','两种互补性','较强模型始终领先，按题分配仍然可能有用',
'回到实际选模问题。把两款模型面对同一候选池的平均胜率之差记为 D。先用一个例子区分“升级哪些题”和“哪款更强”。',
duo('<div class="chartTitle">说明示例　两类题各占一半</div>'+tab('题目|模型 A|模型 B|A 领先',[
['简单题','72%','70%','2 点'],['复杂题','80%','70%','10 点']],1)+
'<div class="calc">A 只能调用一半时，随机分配的平均胜率是 <b>73%</b>。若复杂题全给 A、简单题全给 B，平均胜率为 <b>75%</b>。</div>',
note('固定用量的分配价值','A 的优势随题变化。最有利占比下的收益等于 D 到自身均值的平均绝对距离的一半。'+formula('½ E|D − E D| = 2 点'))+
note('不限预算的切换价值','A 在两类题都更强，始终选 A 已经最优。超过更强单模的收益为'+formula('½ (E|D| − |E D|) = 0 点'))),
'有限配额下，优先把升级机会留给优势最大的题。不限预算时，只有两款模型各有擅长的题，切换才能超过更强单模。','theory heat')
groups=rows('complementarity/groups')[:5]
e=[(t,*(float(r[k]) for k in ['dr_pp','dr_pp_lo','dr_pp_hi'])) for r,t in zip(groups,['最低 20%','第二组','第三组','第四组','最高 20%'])]
page('groups','模型互补性','300 对模型验证','预测互补性越强，按题分配的平均收益越高',
'25 款模型共有 300 种组合。先用十维预测为每对挑出最有利的调用比例，再按预测分配收益从低到高分成五组，每组 60 对。',
duo(plot('留出投票支持预测排名吗？',dotplot(e,(-1,5),[-1,0,1,2,3,4,5],4),
'纵轴按预测互补性分组，横轴为相对本对同占比随机分配的 DR 增益（百分点）。横线为逐点 95% 区间。各组内模型对等权，跨组比较共用同一批首问重抽。'),
stat('+3.50','个百分点，最高组减最低组。差值的 95% 区间为 2.62 至 4.49。')+
note('按组合逐一核对','预测互补性与 DR 收益的等级相关为 0.624。统一把两款模型各用一半，相关仍为 0.608。'),'wide'),
'互补性反映同一对模型内部重新分配的收益。要判断哪一对值得部署，还要比较绝对胜率与费用。','evidence heat theory')
page('tradeoff','模型互补性','互补性与绝对表现','互补性排名第一的组合，绝对胜率仍低于单用 R1',
'在各自最有利的预测占比下比较分配增益。再回到同样的历史价格表，查看按题路由后的平均胜率。',
duo('<div class="chartTitle">同一批 9,200 道题上的 DR 估计</div>'+tab('调用方案|美元 / 千次|平均胜率',[
['Sonnet 4 ＋ Gemma 3','3.28','56.67%'],['只用 DeepSeek R1','2.03','63.84%'],['R1 ＋ Gemini 2.5 Pro','5.00','66.93%']],1,
'第一行取该对的最大预测分配收益占比。第三行固定 5 美元预算。三行用于对照费用和绝对表现，各自的支出不同。'),
note('为什么分配增益很高','Sonnet 4 与 Gemma 3 按题分配比这两款同用量随机混合高 6.78 点。但单用 R1 每千次少花 1.25 美元，胜率还高 7.17 点。')+
note('为什么之前选择 R1 与 Pro','两者的预测分配潜力仅排第 282。由于基础胜率较高，5 美元档五折仍选出了这一对。')),
'选择组合要同时看它能赢多少，以及其他模型在相同预算下能赢多少。两者之差决定了按题路由的实际价值。','choice heat evidence')
page('findings','研究结论','结论与证据范围','读题能更准确地预测赢家，同预算收益仍待确认',
'人类投票可以检验赢家预测和路由收益。模拟实验进一步回答，怎样用相同票数更容易检出小幅收益。',
'<div class="recap">'+''.join('<div><span>'+idx+'</span><div><b>'+h+'</b><p>'+p+'</p></div><div class="value">'+n+'<small>'+s+'</small></div></div>' for idx,h,p,n,s in [
('01','给定对战双方，能否更准确地猜中人类选择？','3,808 张开发票中多猜对 58 张。准确率从 62.95% 提高到 64.47%。','+1.52 点','95% 区间 [0.47, 2.54]'),
('02','固定预算和调用次数，按题选模型能多赢多少？','每千次 5 美元，十维分配的 DR 胜率为 66.93%，同配额随机为 65.61%。','+1.32 点','95% 区间 [−0.62, 3.18]'),
('03','怎样更容易检测小幅收益？','设真实增益为 1 点，固定 9,362 票。让目标模型出场并优先抽分歧题，模拟检出率明显提高。','17% → 86%','Arena 配对 → 分歧优先')])+'</div>',
'同预算的个性化收益取决于模型优势随题目变化的程度。评价这项收益，还需要足够多涉及候选模型的真实对战。','compare matching pairing evidence')

def icon(name):
    shape={
     'toc':'M4 5h2m4 0h10M4 12h2m4 0h10M4 19h2m4 0h10',
     'full':'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',
     'left':'M19 12H5M11 6l-6 6 6 6',
     'right':'M5 12h14m-6-6 6 6-6 6',
     'close':'M6 6l12 12M18 6 6 18',
     'text':'M4 3h16v18H4zM8 8h8m-8 4h8m-8 4h5',
     'print':'M6 9V3h12v6M6 17H3V9h18v8h-3M6 14h12v7H6z',
     'detail':'M12 6Q7 3 2 5v15q5-2 10 1 5-3 10-1V5q-5-2-10 1v15',
     'start':'M4 4h16v13H4zM12 17v4m-5 0h10'
    }[name]
    return f'<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="{shape}"/></svg>'
def assemble(archive,refs,data):
    sheets=[];index=[];last=None
    refs={**refs,'sources':('资料来源与复现','')}
    for i,p in enumerate(pages):
        group=p['section'];num=f'{i+1:02}'
        if group!=last:
            index.append('<div class="indexTitle">'+group+'</div>')
            last=group
        index.append(f'<button data-jump="{i}"><span>{num}</span>{p["short"]}</button>')
        if i==0:
            content=p['content']
        else:
            label=f'<div class="headLine"><span>{group}</span><i></i>{p["short"]}</div>'
            content=f'''{label}<h2>{p["title"]}</h2><div class="setup">{p["setup"]}</div>
            <div class="s-main">{p["content"]}</div>
            <div class="take"><span>结论</span><div>{p["conclusion"]}</div></div>'''
        details=''.join(f'<button class="ref" data-ref="{k}">{refs[k][0][3:]}</button>' for k in p['refs'])
        sheets.append(f'''<section class="sheet" id="p-{p['key']}" aria-label="{num} {p['short']}">
        <div class="paper{' first' if i==0 else ''}">{content}<div class="folio">ARENA　 /　 LLM ROUTING　　 {num}　/　{len(pages)}</div></div>
        <div class="linked"><span>本页附录</span>{details}</div></section>''')
    # The previous full experiments remain independently accessible, with their original tables.
    articles=re.findall(r'<article id="[^"]+">.*?</article>',archive,flags=re.S)
    assert len(articles)==len(refs)
    options=''.join(f'<option value="{k}">{name}</option>' for k,(name,_) in refs.items())
    # Keep the pre-existing appendix styles and controls isolated from the presentation.
    css=(HERE/'report.css').read_text(encoding='utf8')+'\n'+(HERE/'story.css').read_text(encoding='utf8')
    js=(HERE/'report.js').read_text(encoding='utf8')
    js=js[js.index('const modal='):]
    ui=(HERE/'story.js').read_text(encoding='utf8')
    return f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>同样的预算，按题选模型能提高胜率吗？｜Arena 路由实验报告</title><style>{css}</style></head>
    <body class="deck">
    <div class="toolbar">
    <div class="tleft"><button id="menu" aria-label="展示目录" title="展示目录">{icon('toc')}<span>目录</span></button>
    <div class="brandline">LLM ROUTER <i></i> <span>实验报告</span></div></div>
    <div class="tright">
    <button id="reading">{icon('text')}<span>连续阅读</span></button>
    <button id="allReports">{icon('detail')}<span>实验附录</span></button>
    <button id="printSlides" title="打印正文或另存为 PDF" aria-label="打印正文">{icon('print')}</button>
    <button id="full" title="全屏展示（F）" aria-label="全屏展示">{icon('full')}</button>
    </div></div><div id="stage">{''.join(sheets)}</div>
    <div id="controls"><div id="track"></div><div class="footerInner">
    <div class="arrows"><button id="prev" aria-label="上一页">{icon('left')}</button><span aria-live="polite" id="num"></span><button id="next" aria-label="下一页">{icon('right')}</button></div>
    <div class="keyhint">←   →　翻页　　 F　全屏</div><button id="reference">{icon('detail')}<span>本页数据与方法</span></button>
    </div></div>
    <dialog id="contents"><div class="dhead"><b>展示目录</b><button aria-label="关闭目录" data-close>{icon('close')}</button></div><div class="indexBody">{''.join(index)}</div></dialog>
    <dialog id="appendix"><div class="dhead"><b>实验附录</b><select id="pick" aria-label="选择实验记录">{options}</select>
    <button id="expand">展开附表</button><button aria-label="关闭附录" data-close>{icon('close')}</button></div>
    <div id="localRefs"></div><main id="studies">{''.join(articles)}</main></dialog>
    <dialog id="zoom"><div class="zoomtools"><span id="imageLabel"></span><button id="size">原图尺寸</button><button id="close">关闭</button></div><div class="viewbox"><img id="zoomImage" alt=""></div></dialog>
    <script>const reportData={data};const $=id=>document.getElementById(id);const all=sel=>Array.from(document.querySelectorAll(sel));\n{js}\n{ui}</script></body></html>'''
