import sys, inspect, numpy as np, pandas as pd
from pathlib import Path
H=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(H.parent/'체크리스트 검증'/'src')); sys.path.insert(0,str(H/'src'))
import live_rules as L
from optimize import Runner, spy_monthly
from checklist import DEFAULT
from valuation import VDEFAULT
from backtest import perf
from persist import EXP
sel=(H/'results'/'selected.txt').read_text(encoding='utf-8').split(',')
R=Runner('first'); months,ranks,grades,ret=L.prep(R)
f=pd.read_parquet(H/'results'/'features.parquet').drop_duplicates(['cik','cy']); f['cik']=f.cik.astype(int)
_,st=R.state({**DEFAULT},{**VDEFAULT}); by=dict(tuple(st.groupby('m'))); sicm=f.dropna(subset=['sic']).drop_duplicates('cik').set_index('cik').sic.astype(str).str.zfill(4).str[:2]
order,keep={},{}
for m in months:
    s=by.get(m)
    if s is None: continue
    s=s[s.cik.isin(R.mc.columns)].merge(f[['cik','cy']+[c for c in sel if c not in s.columns]],on=['cik','cy'],how='left').set_index('cik')
    s['mcap']=R.mc.loc[m,s.index].values
    s=s[(s.mcap>=10e9)&~s.sector_excl.fillna(False).astype(bool)&s.grade.isin(['S','A','G'])]
    if s.empty: continue
    c=sum((EXP[k]*s[k]).rank(pct=True).fillna(.5) for k in sel)/len(sel)
    fy=(s.fcf_sbc/s.mcap).rank(pct=True)
    c=c.sort_values(ascending=False); keep[m]=set(c.index[:max(20,len(c)//2)]); order[m]=[x for x in c.index if not fy[x]<=.10]
src=inspect.getsource(L.run)
def pick(m,V):
    kept=[c for c in V if c in keep[m]]; n={}
    for c in kept: n[sicm.get(c)]=n.get(sicm.get(c),0)+1
    for c in order[m]:
        if len(kept)>=20: break
        k=sicm.get(c)
        if c not in kept and n.get(k,0)<5: kept.append(c); n[k]=n.get(k,0)+1
    return kept
import re
a="            kept = [c for c in V if c in set(rk[:KEEP])]\n            new = kept + [c for c in rk if c not in kept][:max(0, N - len(kept))]\n"
assert a in src
ns=dict(vars(L)); ns['pick']=pick; exec(src.replace(a,"            new = pick(m, V)\n"),ns); run3=ns['run']
spy=spy_monthly().dropna(); rows=[]
for nm,s0,fn,rk in(('v2',None,L.run,ranks),('v3',None,run3,order)):
    for tax in(0,.22):
        x=fn(months,rk,grades,ret,R.tri,'trim10','quarter',2,tax_rate=tax)
        # 2022-04~ 세후는 그 구간에 새로 산 것으로 계산: 이전 평가익의 세금이 섞이지 않게 (2026-12-01 정정)
        m2=[q for q in months if q>=pd.Period('2022-01','M')]; x2=fn(m2,rk,grades,ret,R.tri,'trim10','quarter',2,tax_rate=tax)
        for st0,lab in(('2011-07','전체'),('2022-03','2022-04~')):
            p=L.summarize(x if st0<'2022' else x2,st0); rows.append(dict(전략=nm,세금=tax,구간=lab,CAGR=p['CAGR'],Sharpe=p['Sharpe'],MDD=p['MDD'],매매=p['traded/yr']))
for st0,lab in(('2011-07','전체'),('2022-03','2022-04~')):
    z=spy[(spy.index>pd.Period(st0,'M'))&(spy.index<=months[-1])]; p=perf(z); t=L.spy_after_tax(z)**(12/len(z))-1
    for tax,c in((0,p['CAGR']),(.22,t)): rows.append(dict(전략='SPY',세금=tax,구간=lab,CAGR=c,Sharpe=p['Sharpe'],MDD=p['MDD'],매매=0))
D=pd.DataFrame(rows); D.to_csv(H/'results'/'portfolio.csv',index=False,encoding='utf-8-sig'); print(D.round(3).to_string())
print('통과 종목 중앙',np.median([len(v) for v in order.values()]),'2013-01',len(order[pd.Period('2013-01','M')]))
m=months[-1]; nm=f.drop_duplicates('cik',keep='last').set_index('cik').name; print(m,[str(nm.get(c))[:18] for c in pick(m,{})])
