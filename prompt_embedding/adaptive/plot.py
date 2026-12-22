"""Monte Carlo evidence for the incremental value of sampling weights."""
from pathlib import Path
import csv,logging,sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from panel5000.plot import chinese_font
OUT=BASE/'local/adaptive'
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
ink='#163247';muted='#516779';grid='#dce5eb'
blue='#4977ae';teal='#007460';rust='#be581f'
styles=[('plugin','按已有胜率预测固定抽样',blue),('adaptive','五轮自适应抽样',teal),('oracle','已知真实胜率的最优抽样',rust)]
mpl.rcParams.update({'font.family':chinese_font(),'font.size':11,'pdf.fonttype':42,
        'text.color':ink,'axes.labelcolor':muted,'axes.unicode_minus':False,'ytick.color':muted,
        'xtick.color':muted,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
        **{'axes.spines.'+k:False for k in ['top','bottom','left','right']}})
def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=145,facecolor='white')
    plt.close(fig)
def main():
    runs=read('results');compare=read('contrasts')
    fig=plt.figure(figsize=(12.8,9.5))
    fig.text(.052,.926,'分歧优先已经接近最优，继续调整抽样权重能改善多少？',weight='bold',size=19.5)
    fig.text(.053,.879,'每千次 5 美元    /    每次 9,362 张偏好票    /    两列分别为 IPS 和 DR 设计抽样分布    /    所有变化均相对分歧优先',color=muted,size=11.2)
    fig.legend(handles=[Patch(color=c,label=l) for _,l,c in styles],loc='upper center',bbox_to_anchor=(.5,.858),
               ncol=3,columnspacing=3.5,handlelength=1.65,frameon=False,fontsize=11)
    targets=['0','0.5','1','2','3','5']
    x=np.arange(6)
    for z,m in enumerate(['ips','dr']):
        left=.088+z*.47
        a=fig.add_axes([left,.513,.394,.221])
        b=fig.add_axes([left,.169,.394,.202])
        a.set_title(('IPS    逆概率加权' if z==0 else 'DR    双重稳健估计'),loc='left',pad=11,size=13,weight='bold')
        b.set_title('自适应抽样的检出率变化',loc='left',pad=11,size=11.5,weight='bold')
        for ax in [a,b]:
            ax.set_xticks(x,targets);ax.set_xlim(-.53,5.53)
            ax.grid(axis='y',color=grid,lw=.75);ax.tick_params(labelsize=10,pad=6)
            ax.axvspan(1.55,2.45,color='#edf3f5',zorder=-2)
            ax.set_xlabel('真实胜率增益（百分点）',labelpad=6)
        a.set_ylim(0,3);a.set_yticks([0,.5,1,1.5,2,2.5,3]);a.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
        if not z:
            a.set_ylabel('估计方差降幅',labelpad=8);b.set_ylabel('检出率变化（百分点）',labelpad=9)
        for j,(r,l,col) in enumerate(styles):
            y=np.asarray([float(v['var_reduction_pct']) for v in runs if v['method']==m and v['rule']==r])
            a.bar(x+.239*(j-1),y,width=.205,color=col,zorder=2)
            if r=='adaptive':
                a.text(2,y[2]+.33,f'{y[2]:.2f}%',ha='center',size=10.3,weight='bold',color=col)
        diffs=[v for v in compare if v['method']==m and v['left']=='adaptive' and v['right']=='disagreement']
        y,lo,hi=np.array([[float(v[f]) for f in ('power_diff_pp','mc_low','mc_high')] for v in diffs]).T
        b.set_ylim(-.7,1.84);b.set_yticks([-.5,0,.5,1,1.5])
        b.axhline(0,color=ink,lw=1)
        for i,(v,l,u) in enumerate(zip(y,lo,hi)):
            if l==u:
                b.text(i,.07,'0',ha='center',color=muted,size=10.7)
                continue
            b.errorbar(i,v,yerr=[[v-l],[u-v]],fmt='o',ms=7.5,color=teal,ecolor=teal,
                        elinewidth=1.65,capsize=4,mew=1.,mec='white',zorder=4)
        b.text(2,hi[2]+.095,f'{y[2]:+.3f}',ha='center',weight='bold',color=teal,size=10.4)
    fig.text(.053,.065,'上排为条件方差计算出的降幅。下排误差线是两种抽样规则之间功效差的 95% 模拟误差区间。真实收益为 0 时比较误报率。',color=muted,size=10.1)
    fig.text(.053,.031,'灰色列模拟 100,000 次，其余各档 10,000 次。下排只标 0 的位置表示每次检验的结论均一致。理论最优以最小化方差为目标。',color=muted,size=10.1)
    save(fig,'comparison')
if __name__=='__main__':main()
