from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import pdist,squareform
from scipy.optimize import least_squares
root=Path(__file__).resolve().parents[1]/"local"/"panel8"
d=pd.read_csv(root/"scores.csv",na_values=['?'])
names=['DS','Qwen4','GLM','Hy4','Sonnet','Hydrogen','Kimi','Luna']
idx=pd.MultiIndex.from_product([names,range(1,6),d.id.unique()])
x=d.set_index(['judge','round','id']).reindex(idx).iloc[:,1:].to_numpy(float).reshape(8,5,-1)
x=x[:,:,np.isfinite(x).all((0,1))]
assert x.shape==(8,5,1717)
v=x.var(1,ddof=1).mean(1)
dist=pdist(x.mean(1))/np.sqrt(x.shape[2])
D=squareform(dist)
rng=np.random.default_rng(731)
def fit():
    y=least_squares(lambda p:pdist(p.reshape(8,2))-dist,rng.normal(size=16),ftol=1e-11).x.reshape(8,2)
    return y-y.mean(0)
y=min((fit() for _ in range(64)),key=lambda z:np.linalg.norm(pdist(z)-dist))
y=y@np.linalg.svd(y,full_matrices=False)[2].T
y*=np.sign(y[0])
stress=np.linalg.norm(pdist(y)-dist)/np.linalg.norm(dist)
print(stress,np.max(abs(pdist(y)-dist)))
print(pd.DataFrame(np.c_[y,v,D],index=names,columns=['x','y','v']+names).round(3).to_string())

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
ink='#112f47'; teal='#08796c'; gray='#456175'
fig=plt.figure(figsize=(14,7.25),facecolor='white')
def line(x,y,t,size,c=ink):
    fig.text(x,y,t,fontsize=size,fontproperties=font,color=c,va='center')
line(.025,.945,'A   评审之间的距离与自身波动',18)
line(.025,.885,'圆心越近，评分越相似。半径与五轮评分的平均方差成正比。',11,gray)
line(.526,.945,'B   每对评审的原始距离',18)
line(.526,.885,'数值越小、颜色越深，两位评审给出的分数越接近。',11,gray)
ax=fig.add_axes([.016,.10,.463,.75],aspect='equal')
ax.set(xlim=(-.63,.65),ylim=(-.61,.69))
ax.set_axis_off()
labels=['DeepSeek','Qwen4','GLM','Hy4','Sonnet','Gemini','Kimi','GPT Luna']
for i,((a,b),var) in enumerate(zip(y,v)):
    c=teal if i in [4,6] else '#336791'
    rad=var*.67
    ax.add_patch(Circle((a,b),rad,facecolor=c+'24',edgecolor=c,lw=1.75))
    ax.scatter(a,b,s=29,color=c)
    sign=-1 if i in [2,3,5,7] else 1
    ax.text(a,b+sign*(rad+.017),labels[i]+'\n'+f'{var:.3f}',fontsize=12,weight='semibold',color=ink,ha='center',va='bottom' if sign>0 else 'top',linespacing=1.22)
ax.plot(*y[[4,6]].T,color=teal,ls=':',lw=1.6)
ax2=fig.add_axes([.585,.162,.395,.623])
order=[4,6,5,0,7,2,1,3]
z=D[order][:,order]
np.fill_diagonal(z,np.nan)
ax2.imshow(z,aspect='auto',cmap=LinearSegmentedColormap.from_list('map',['#00665d','#88cabe','#f4f7f9']),vmin=.49,vmax=.79)
for (i,j),n in np.ndenumerate(z):
    ax2.text(j,i,'—' if i==j else f'{n:.3f}',ha='center',va='center',fontsize=10.9,color='white' if n<.58 else ink)
ax2.set_xticks(range(8),[labels[j] for j in order],rotation=30,ha='left',rotation_mode='anchor')
ax2.set_yticks(range(8),[labels[j] for j in order])
ax2.xaxis.tick_top()
ax2.tick_params(length=0,labelsize=10.5,colors=ink,pad=6)
for k in range(7):
    ax2.axhline(k+.5,color='white',lw=2)
    ax2.axvline(k+.5,color='white',lw=2)
for sp in ax2.spines.values(): sp.set_visible(False)
line(.025,.047,'圆旁数字为平均方差（分²）。虚线连接原始距离最近的一对。',11,gray)
line(.526,.095,'距离为五轮均分的均方根差（分），计算使用 1,717 个完整评分项。',11,gray)
line(.526,.047,'左图为二维近似，横纵方向无独立含义。精确比较请读本表。',11,gray)
fig.savefig(root/'judge_map.png',dpi=190)
fig.savefig(root/'judge_map_preview.png',dpi=82)
pd.DataFrame(np.c_[v,D],index=labels,columns=['variance']+labels).to_csv(root/'judge_map.csv',index_label='judge')
