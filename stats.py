from pathlib import Path
import sys
import numpy as np
import pandas as pd
out=Path(sys.argv[1])
states=pd.read_csv(out/'states.csv')
assert states[['np','nn']].min().min()>0
rows=[]
def evaluate(case,B=6,omit=0):
    df=pd.read_csv(out/(case+'.csv'))
    E=df.filter(regex='^error_')
    E.columns=E.columns.str[6:]
    L=(E*100).pow(2).groupby(df.return_month).mean()
    if not omit and B==6:L.to_csv(out/(case+'_loss.csv'))
    for i,j in [('M0','M1'),('M2','M3'),('M2','M4'),('M3','M4'),('M0','F1'),('M2','F3')]:
        if j in L:L['D'+i[-1]+j.replace('M','')]=L[i]-L[j]
    L['Q']=L.D24-L.D01
    L['control']=L.D23-L.D01
    for (definition,k),s in states[states.case==case].groupby(['definition','sector']):
        s=s.set_index('month')
        s['diff']=s.plus-s.minus
        for name in ['plus','minus','diff','sp','sn','hp','hn']:
            L[definition+str(k)+name]=s[name]
    if omit:L=L[~L.index.str.startswith(str(omit))]
    N=len(L)
    rng=np.random.default_rng(20261214+omit)
    dates=pd.PeriodIndex(L.index,freq='M').asi8
    starts=np.where(dates[B-1:]-dates[:N-B+1]==B-1)[0]
    ix=(rng.choice(starts,(10000,N//B,1))+np.arange(B)).reshape(10000,N)
    weights=np.zeros((10000,N))
    np.add.at(weights,(np.arange(10000)[:,None],ix),1/N)
    S=pd.DataFrame(weights@L.values,columns=L.columns)
    M=L.mean()
    assert np.allclose(S.Q,S.control+S.D34,atol=1e-12,rtol=0)
    for name in ['D01','D23','D24','D34','D0F1','D2F3']:
        if name in S:
            base='M'+name[1]
            S['rel'+name]=100*S[name]/S[base]
            M['rel'+name]=100*M[name]/M[base]
    R=pd.DataFrame(dict(value=M,se=S.std(),lo=S.quantile(.025),hi=S.quantile(.975)))
    for family in [['D01','D23','D24','Q','control','D34'],['mean'+str(k)+v for k in range(3) for v in ('plus','diff')]]:
        p=((S[family]-M[family]).abs().ge(M[family].abs()).sum()+1)/10001
        p=p.sort_values()
        R.loc[p.index,'holm']=(p*np.arange(6,0,-1)).cummax().clip(upper=1)
    rows.append(R.assign(case=case,block=B,omit=omit))
evaluate('main')
evaluate('main',12)
evaluate('clean')
evaluate('short')
for year in range(2010,2017):evaluate('main',omit=year)
pd.concat(rows).to_csv(out/'results.csv',index_label='metric')
