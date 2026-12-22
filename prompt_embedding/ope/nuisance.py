"""Estimate the probability of each unordered logged pair on other prompt folds only."""
import numpy as np
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize

def fit_probs(a,b,week,zh,tags,weight,tr,va,m,mode='context',*,return_all=False):
    # Model log p_ab proportional to pair effect + model effects by week, language
    # and coarse prompt features. Avoid fitting hundreds of empty pair x week cells.
    i,j=np.triu_indices(m,1)
    d=len(i)
    idx=np.full((m,m),-1,dtype=int)
    idx[i,j]=idx[j,i]=np.arange(d)
    code=idx[a,b]
    assert code.min()>=0 and (a!=b).all()
    counts=np.bincount(code[tr],weights=weight[tr],minlength=d)
    nweek=week.max()+1
    if mode=='pooled':
        p=(counts+2)/(counts.sum()+2*d)
        if return_all:return np.broadcast_to(p,(int(va.sum()),d))
        return p[code[va]],counts[code[va]]
    key=[week,zh]
    reg=[.05]+[8.]*nweek+[20.]
    if mode=='context':
        key.extend([tags[:,7],tags[:,8],(tags[:,9]>=3).astype(int),
                    (tags[:,:7].sum(1)>=5).astype(int)])
        reg.extend([40.]*4)
    elif mode!='time':raise ValueError(mode)
    contexts,g=np.unique(np.column_stack(key),axis=0,return_inverse=True)
    X=np.c_[np.ones(len(contexts)),np.eye(nweek)[contexts[:,0].astype(int)],contexts[:,1:]]
    n=X.shape[1]
    penalty=np.r_[np.full(d,10.),np.repeat(reg,m)]
    design=np.eye(m)[i]+np.eye(m)[j]
    obs=np.zeros((len(contexts),d))
    np.add.at(obs,(g[tr],code[tr]),weight[tr])
    total=obs.sum(1)
    def logits(w):
        return w[:d]+(X@w[d:].reshape(n,m))@design.T
    def fg(w):
        z=logits(w)
        loss=total@logsumexp(z,axis=1)-(obs*z).sum()+.5*w@(penalty*w)
        r=total[:,None]*softmax(z,axis=1)-obs
        grad=np.r_[r.sum(axis=0),(X.T@(r@design)).ravel()]+penalty*w
        return loss,grad
    res=minimize(fg,np.zeros_like(penalty),method='L-BFGS-B',jac=True,
                 options={'ftol':1e-13,'maxiter':500,'maxcor':30})
    if not res.success:raise RuntimeError(res.message)
    p=softmax(logits(res.x),axis=1)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-12)
    if return_all:return p[g[va]]
    return p[g[va],code[va]],counts[code[va]]
