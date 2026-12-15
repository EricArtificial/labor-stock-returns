from pathlib import Path
import itertools, sys, hashlib
import numpy as np
import pandas as pd

out=Path(sys.argv[1])
out.mkdir(parents=True)
source=Path(sys.argv[2])
print(hashlib.sha256(source.read_bytes()).hexdigest(),np.__version__,pd.__version__)
d=pd.read_csv(source).sort_values(['return_month','permno']).reset_index(drop=True)
t=pd.PeriodIndex(d.feature_month,freq='M')
assert (t+1==pd.PeriodIndex(d.return_month,freq='M')).all()
d.index=t
cols=list(d.columns[12:19])+['macro_backfilled']
assert d.groupby(level=0)[cols].nunique().max().max()==1
macro=d.groupby(level=0)[cols].first().reindex(pd.period_range(t.min(),t.max(),freq='M'))
l=macro.iloc[:,4:7]
past=l.shift().rolling(6)
h=past.mean()
strict=(past.min()>0).astype(int)-(past.max()<0).astype(int)
clean=macro.macro_backfilled.rolling(7).max().eq(0).loc[t].values
returns=d.set_index('permno',append=True).RET.unstack().reindex(macro.index)
hr=(returns.shift()+1).rolling(11).apply(np.prod,raw=True)-1
u=hr.to_numpy()[hr.index.get_indexer(t),hr.columns.get_indexer(d.permno)][:,None]
x=d.iloc[:,5:12].values
r=x[:,6:]
z=d.iloc[:,12:16].values
a=l.loc[t].values
b=h.loc[t].values
X=np.c_[x,z,z*r,a,b,u,a*b,b*r,a*u,a*r,a*b*r]
groups=np.repeat(np.arange(1,7),[7,8,3,13,3,3])
y=d.RET_t_plus_1.values
month=d.return_month.values
ok=np.isfinite(X).all(1)&np.isfinite(y)
test=d.split.eq('test').values
assert ok[test].all()
samples=[]
for label,mask in [('raw',~test),('complete',ok&~test),('clean',ok&clean&~test),('raw test',test),('test',test&ok)]:
    samples.append([label,d.permno[mask].nunique(),len(set(month[mask])),mask.sum(),month[mask][0],month[mask][-1]])
print(samples)
pd.DataFrame(samples,columns='sample stocks months rows start end'.split()).to_csv(out/'sample.csv',index=False)
models={'M0':'123','M1':'1235','M2':'1234','M3':'12345','M4':'123456','F1':'1235','F3':'12345'}
params=[]
states=[]
for case in ['main','clean','short']:
    keep=ok&(clean if case=='clean' else True)
    assert keep[test].all()
    result=d.loc[test,['return_month','permno','RET_t_plus_1']].reset_index(drop=True)
    for model,gs in models.items():
        if case!='main' and model.startswith('F'):continue
        if case=='short' and model in ['M0','M1']:
            for prefix in ['','error_']:result[prefix+model]=main[prefix+model]
            continue
        idx=np.flatnonzero(np.isin(groups,list(map(int,gs))))
        if case=='short':idx=np.setdiff1d(idx,[21,28,29,30])
        grid=[(.01,.1,1.,10.)]*len(gs)
        if model.startswith('F'):
            grid=[(v,) for v in chosen['M'+str(int(model[1])-1)]]+[grid[-1]]
        P=np.array(list(itertools.product(*grid)))
        penalties=P[:,[gs.index(str(g)) for g in groups[idx]]]
        def fit(mask,pen):
            A=X[mask][:,idx]
            c,s=A.mean(0),A.std(0)
            A=(A-c)/s
            Y=y[mask]
            G=A.T@A/len(Y)
            B=np.broadcast_to(G,(len(pen),*G.shape)).copy()
            j=np.arange(len(idx))
            B[:,j,j]+=pen
            w=np.linalg.solve(B,(A.T@(Y-Y.mean())/len(Y))[:,None])[:,:,0]/s
            return w,Y.mean()-w@c
        loss=0
        for year in range(2005,2010):
            W,C=fit(keep&(month<str(year)),penalties)
            v=keep&(month>=str(year))&(month<str(year+1))
            _,inv,n=np.unique(month[v],return_inverse=True,return_counts=True)
            assert len(n)==12
            V=np.c_[X[v][:,idx],np.ones(v.sum()),y[v]]
            T=np.c_[W,C,-np.ones(len(C))]
            loss=loss+((T@(V.T@(V/n[inv,None])))*T).sum(1)
        i=loss.argmin()
        if model=='M0':chosen={}
        chosen[model]=P[i]
        params.append([case,model,loss[i]*1e4/60,*[P[i,gs.index(g)] if g in gs else None for g in '123456']])
        pred=[]
        for m in np.unique(month[test]):
            train=keep&(month<m)
            W,C=fit(train,penalties[i:i+1])
            v=month==m
            pred.extend(X[v][:,idx]@W[0]+C[0])
            if model!='M4':continue
            w=np.zeros(37)
            w[idx]=W[0]
            dates=t[train].unique()
            now=t[v][0]
            L,H,Z=a[v][0],b[v][0],z[v][0]
            for definition,S in [('mean',np.sign(h)),('strict',strict)]:
                for k in range(3):
                    row=[case,m,definition,k,S.loc[now].iloc[k]]
                    for sign in [1,-1]:
                        ref=h.loc[dates].iloc[:,k][S.loc[dates].iloc[:,k]==sign]
                        H1=H.copy()
                        H1[k]=ref.mean()
                        slope=w[6]+Z@w[11:15]+L@w[31:34]+H1@w[25:28]+(L*H1)@w[34:]
                        row.extend([len(ref),H1[k],.01*(w[31+k]+w[34+k]*H1[k]),slope])
                    states.append(row)
        result[model]=pred
        result['error_'+model]=result.RET_t_plus_1-result[model]
    if case=='main':main=result
    result.to_csv(out/(case+'.csv'),index=False)
pd.DataFrame(params,columns='case model validation G1 G2 G3 G4 G5 G6'.split()).to_csv(out/'grid.csv',index=False)
pd.DataFrame(states,columns='case month definition sector state np hp plus sp nn hn minus sn'.split()).to_csv(out/'states.csv',index=False)
