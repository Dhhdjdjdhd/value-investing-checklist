import sys; sys.path.insert(0,'v3 지속성 연구/src')
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import portfolio as p
f=p.f; print('name 결측',f['name'].isna().mean(),'sic 결측',f.sic.isna().mean())
import pandas as pd
co=pd.read_csv('체크리스트 검증/data/sec/companies.csv'); co=co.drop_duplicates('cik').set_index('cik')
import numpy as np
# 결합률
c=[]
for m in p.months[::12]:
    s=p.by.get(m)
    if s is None: continue
    s=s[s.cik.isin(p.order.get(m,[]))].merge(f[['cik','cy','roiic','opm_trend']],on=['cik','cy'],how='left'); c.append((str(m),len(s),round(s.roiic.notna().mean(),2),round(s.opm_trend.notna().mean(),2)))
print(c)
mx=[max(pd.Series([p.sicm.get(x) for x in p.pick(m,{})]).value_counts(),default=0) for m in p.order]; print('업종 최대',max(mx),'sic 없음',sum(p.sicm.get(x) is None for m in p.order for x in p.pick(m,{})))
m=p.months[-1]; print(m,[(co.name.get(x) if not isinstance(co.name,str) else x) if False else co['name'].get(x) for x in p.pick(m,{})])
ch=pd.read_parquet('체크리스트 검증/data/panel/annual_first.parquet',columns=['cik','cy','name','ticker','avail']); print('원본 name 결측',ch['name'].isna().mean(),'최신 avail',ch.avail.max())
nm=f.cik.map(co['name']).fillna('').str.upper(); b=nm.str.contains(r'\bTRUST\b|\bETF\b|\bFUND\b'); u=b&(f.grade!='X')&~f.sector_excl.fillna(False).astype(bool)&((f.rev>=1e9)|(f.ni>=1e8))&f.cy.between(2011,2020); print('표본 중 신탁·펀드',int(u.sum()))
