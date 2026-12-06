import sys; sys.path.insert(0,'.')
import numpy as np,pandas as pd
import live_rules as L
from optimize import Runner,spy_monthly
from backtest import perf
R=Runner('first'); M,rk,gr,ret=L.prep(R); mc=R.mc
def st(r2):
    x=L.run(M,r2,gr,ret,R.tri,'trim10','quarter',2); x0=L.run(M,r2,gr,ret,R.tri,'trim10','quarter',2,tax_rate=0)
    p=L.summarize(x); p0=L.summarize(x0); return [p['CAGR'],p['Sharpe'],p0['CAGR'],p0['Sharpe'],p0['MDD'],L.summarize(x0.loc[:'2018-12'])['CAGR'],L.summarize(x0,'2018-12')['CAGR'],L.summarize(x0,'2022-03')['CAGR']]
print('세후,세후Sh,세전,세전Sh,MDD,11-18,19~,22.4~'); v=np.array(st(rk)); print('v2',v.round(4),flush=True)
o=[]
for i in range(60):
    g=np.random.default_rng(i); s=dict(zip(mc.columns,g.random(mc.shape[1]))); o.append(st({m:sorted(a,key=s.get) for m,a in rk.items()}))
o=np.array(o); print('무작위 중앙',np.median(o,0).round(4)); print('5/95',np.percentile(o,[5,95],0).round(4)); print('v2가 이긴 비율',(v>o).mean(0).round(3))
s=spy_monthly().dropna(); s=s[(s.index>pd.Period('2011-07','M'))&(s.index<=M[-1])]
for a,b in (('2011-07','2030-01'),('2011-07','2018-12'),('2018-12','2030-01'),('2022-03','2030-01')): print('SPY',a,perf(s[(s.index>pd.Period(a,'M'))&(s.index<=pd.Period(b,'M'))]))
print('SPY세후',L.spy_after_tax(s)**(12/len(s))-1)
print('마지막달',M[-1],'패널',mc.shape[1],'주가 중도종료',sum(R.tri[c].last_valid_index()<M[-2] for c in mc.columns),'통과수중앙',np.median([len(a) for a in rk.values()]))
