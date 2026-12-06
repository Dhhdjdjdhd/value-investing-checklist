import sys; sys.path.insert(0,'.')
import numpy as np,pandas as pd,re
import live_rules as L
from optimize import Runner,spy_monthly
from backtest import perf,evaluate_rows,monthly_state
from prices import load_companies
R=Runner('first'); ann0=R.ann.copy(); mc0=R.mc.copy()
C=load_companies().drop_duplicates('cik').set_index('cik'); nm=C.name if False else C['name'].fillna('')
bad=set(nm.index[nm.str.upper().str.contains(r'\bTRUST\b|\bETF\b|\bFUND\b')])
D={}
def go(lab,ann=None,mc=None,drop=(),delay=0,rand=None):
    R.ann=ann0 if ann is None else ann; R.mc=(mc0 if mc is None else mc); R.mc=R.mc[[c for c in R.mc.columns if c not in drop]]; R.cache={}
    months,ranks,grades,ret=L.prep(R)
    if delay:
        ranks={m:ranks[months[i-delay]] for i,m in enumerate(months) if i>=delay and months[i-delay] in ranks}
        grades={m:grades[months[i-delay]] for i,m in enumerate(months) if i>=delay and months[i-delay] in grades}
    if rand is not None:
        rg=np.random.default_rng(rand); score=dict(zip(mc0.columns,rg.random(mc0.shape[1])))
        ranks={m:sorted(v,key=lambda c:score[c]) for m,v in ranks.items()}
    o=[]
    for ph in ((2,) if rand is not None else (2,0,1)):
        x=L.run(months,ranks,grades,ret,R.tri,'trim10','quarter',ph); x0=L.run(months,ranks,grades,ret,R.tri,'trim10','quarter',ph,tax_rate=0)
        o.append([L.summarize(x)['CAGR'],L.summarize(x0)['CAGR'],L.summarize(x0)['Sharpe'],L.summarize(x0)['MDD'],L.summarize(x0.loc[:'2018-12'])['CAGR'],L.summarize(x0,'2018-12')['CAGR'],L.summarize(x0,'2022-03')['CAGR']])
    if rand is None:
        D[lab]=dict(zip(['세후','세전','Sharpe','MDD','11-18','19~','22.4~'],o[0]),평균세후3시점=np.mean([k[0] for k in o])); print(lab,np.round(o,4).tolist(),flush=True)
    return ranks,months,ret,o[0]
rk,months,ret,_=go('기본')
hit={c for v in rk.values() for c in v if c in bad}; hit30={c for v in rk.values() for c in v[:30] if c in bad}
print('이름필터 대상',len(bad&set(mc0.columns)),'관문통과',[nm[c] for c in hit],'30위내',[nm[c] for c in hit30])
go('이름필터 수정',drop=bad)
a=ann0.copy(); a['avail']=pd.to_datetime(a.avail)+pd.Timedelta(days=31); go('공시 31일 늦게',ann=a)
go('1개월 늦게 매매',delay=1)
# 미래 주식수로 채운 구간 제거
f=ann0[ann0.dil_sh.notna()].groupby('cik').avail.min(); mcx=mc0.copy(); n=0
ends=mcx.index.to_timestamp(how='end').normalize()
for c in mcx.columns:
    k=ends<f.get(c,pd.Timestamp('2100-01-01')); n+=mcx.loc[k,c].notna().sum(); mcx.loc[k,c]=np.nan
print('미래 주식수 bfill 월-종목',n,'전체',mc0.notna().sum().sum())
go('주식수 bfill 제거',mc=mcx)
am=ann0.copy(); am['avail']=pd.to_datetime(am.avail)+pd.Timedelta(days=31); go('전부 수정',ann=am,mc=mcx,drop=bad,delay=0)
ra=np.array([go('',rand=i)[3] for i in range(60)]); print('무작위20(관문통과중) 세후/세전/Sharpe/MDD/11-18/19~/22~ 중앙',np.median(ra,0).round(4),'5%',np.percentile(ra,5,0).round(4),'95%',np.percentile(ra,95,0).round(4))
s=spy_monthly().dropna(); sp=lambda a,b='2026-12':perf(s[(s.index>pd.Period(a,'M'))&(s.index<=min(months[-1],pd.Period(b,'M')))])['CAGR']
z=s[(s.index>pd.Period('2011-07','M'))&(s.index<=months[-1])];print('SPY 전체/11-18/19~/22~',sp('2011-07'),sp('2011-07','2018-12'),sp('2018-12'),sp('2022-03'),'세후',L.spy_after_tax(z)**(12/len(z))-1)
mm=[m for m in months if m>=pd.Period('2011-07','M')]
big=mc0.shift(1)>=10e9; ew=ret.where(big).mean(axis=1).loc[mm[1]:]; print('EW대형',perf(ew)['CAGR'])
tri=R.tri; last=tri.apply(lambda x:x.last_valid_index()); cols=mc0.columns
print('패널 주가 종목',len(cols),'끝나기 전 사라진 종목',(last[cols]<months[-2]).sum()); print('연간 재무 회사',ann0.cik.nunique())
print(pd.DataFrame(D).T.round(4).to_string())
