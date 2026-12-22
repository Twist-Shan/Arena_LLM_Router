"""Align comparable open codes to check recurrent concepts. This is a descriptive crosswalk."""
from collections import Counter
import itertools
from open_checks import OUT, free_text, check_sample, dump_json

# Match by meaning, not string overlap. Keep non-alignable branches in the unabridged original inventories.
# A plus joins finer codes of one pass before matching with a broader one from another pass.
ALIGN = [
    ("澄清意图和补齐条件","意图澄清","澄清需求","需求澄清"),
    ("定位并核实资料","事实查证","资料定位与核实","事实查证"),
    ("理解实证依据","研究证据解读","实证解读","研究证据解读"),
    ("识别推断与预测的局限","不确定性判断","判断推断边界","不确定性判断"),
    ("评估风险","风险辨识","风险研判与应对","风险评估"),
    ("比较、评价或推荐","情境推荐+比较评价","比较与评价+按需筛选推荐","比较与推荐"),
    ("解释概念或原理","概念与原理讲解","解释概念与机制","概念辨析+原理与背景讲解"),
    ("按读者基础组织教学","分层教学","按基础讲授","分步教学"),
    ("编写程序或应用","脚本与示例编写+应用开发","编写程序","脚本与编程示例+应用开发"),
    ("阅读与修改现有代码","代码理解与改写","代码审阅与改写","代码审阅与修改"),
    ("由现象或报错诊断","故障诊断","故障诊断","故障诊断"),
    ("给出操作步骤或配置","工具操作与配置","工具操作与配置","操作指导"),
    ("设计提示词","提示词设计","提示词设计","提示词设计"),
    ("按字符或规则精确处理","文本精确处理","字符与规则处理","精确文本处理"),
    ("视觉设计或图文制作","创意与视觉设计+图文成果制作","视觉设计与制作","视觉设计+图像与图表制作"),
]


def aligned(questions,groupings):
    rows={}
    for label,*aliases in ALIGN:
        sets=[]
        for letter,names in zip("ABC",aliases):
            terms=set(names.split("+"))
            lookup=groupings[letter]
            assert terms<=set(itertools.chain.from_iterable(lookup.values()))
            sets.append({pid for pid,gs in lookup.items() if terms.intersection(gs)})
        weights=Counter(itertools.chain.from_iterable(sets))
        rows[label]=dict(mapping=aliases, counts=list(map(len,sets)),
                         at_least_two=sorted([k for k,v in weights.items() if v>=2]),
                         unanimous=sorted(set.intersection(*sets)),
                         any=sorted(set.union(*sets)))
        assert set(rows[label]["any"])<=set(questions)
    return rows


if __name__=="__main__":
    q=check_sample()
    _,g,_=free_text(q)
    result=aligned(q,g)
    for name,obj in result.items():
        print(name, obj["counts"],len(obj["at_least_two"]),len(obj["unanimous"]),",".join(obj["at_least_two"]))
    dump_json(OUT/"alignment.json",result)
