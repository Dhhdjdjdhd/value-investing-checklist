# SOXL 6단계 물타기 간격 비교 (2026-11-28) — 시작 10만, 금액 10/10/20/40/80/160만(최대 320만)
# 자금은 S&P(SPY)에 두고 필요할 때 꺼냄. 평단+목표면 전량 매도 후 다음 날 새 사이클. 비용 0.1%/회.
# 간격: '시작가 대비 누적 하락'(C계열) 또는 '직전 매수가 대비 매번 x%'(G계열)
import sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
exec(open('laoer.py', encoding='utf-8').read().split('FEE = 0.001')[0].replace("DATA = {", "_D = {"))
AMT = np.array([10, 10, 20, 40, 80, 160.])
def cum(levels): return ('cum', levels)
def geo(x): return ('geo', x)
SCH = {'C 10/15/20/25/30%': cum([.10, .15, .20, .25, .30]), 'C 15/25/35/45/55%': cum([.15, .25, .35, .45, .55]),
       '균등 15/30/45/60/75%': cum([.15, .30, .45, .60, .75]), '매번 −15%': geo(.15), '매번 −20%': geo(.20), '매번 −25%': geo(.25)}
def sim(x, s, sch, tgt):
    X, S = x.values, s.values; kind, p = sch
    su = 40000 / S[0]; xu = inv = 0.0; k = 0; p0 = last = None; cyc = []; c0 = 0; fresh = True; worst = 0
    for i in range(len(X)):
        px = X[i]
        if fresh:
            a = AMT[0]; su -= a / S[i]; xu += a * .999 / px; inv = a; k = 1; p0 = last = px; c0 = i; fresh = False; continue
        if px >= inv / xu * (1 + tgt):
            su += xu * px * .999 / S[i]; cyc.append((i - c0, k, worst)); xu = inv = 0; worst = 0; fresh = True; continue
        if k < 6:
            line = p0 * (1 - p[k - 1]) if kind == 'cum' else last * (1 - p)
            if px <= line:
                a = AMT[k]; su -= a / S[i]; xu += a * .999 / px; inv += a; k += 1; last = px
        worst = min(worst, xu * px - inv)
    end = su * S[-1] + xu * X[-1]
    return end - 40000 * S[-1] / S[0], cyc, (xu * X[-1] - inv if xu else 0), k
sources = {'SOXL 실제 2010~': _D['SOXL 실제 2010~'][0], 'SOXL 가상 1994~': _D['SOXL 가상 1994~'][0]}
rows = []
for sn, x in sources.items():
    x = x.copy(); s = spy.reindex(x.index).ffill(); m = s.notna(); x, s = x[m], s[m]
    for nm, sch in SCH.items():
        for tgt in (0.05, 0.10):
            d_full, cyc, openpl, kend = sim(x, s, sch, tgt)
            rl = []
            for d in pd.date_range(x.index[0], x.index[-1] - pd.DateOffset(years=5), freq='MS'):
                w = (x.index >= d) & (x.index < d + pd.DateOffset(years=5))
                if w.sum() < 1100: continue
                rl.append(sim(x[w], s[w], sch, tgt)[0])
            rl = np.array(rl); cy = pd.DataFrame(cyc, columns=['days', 'k', 'worst'])
            rows.append(dict(데이터=sn, 간격=nm, 목표=f'+{int(tgt*100)}%', 이긴비율=(rl > 0).mean() * 100, 평균만=rl.mean(), 최악만=rl.min(),
                             사이클=len(cy), 단계6비율=(cy.k == 6).mean() * 100, 최장일=cy.days.max() * 365 / 252,
                             최악평가손만=min(cy.worst.min(), openpl), 현재단계=kend, 현재평가손익만=openpl))
R = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(R.to_string(index=False, float_format=lambda v: f'{v:,.1f}'))
R.to_csv(OUT + 'soxl6.csv', index=False, encoding='utf-8-sig')
