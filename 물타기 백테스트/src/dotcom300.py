# 닷컴 때 SOXL 6단계(320만) 다 쓴 뒤 300만을 더 넣으면? (가상 SOXL, 균등 15/30/45/60/75%, 목표 +5%)
import sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
exec(open('laoer.py', encoding='utf-8').read().split('FEE = 0.001')[0].replace("DATA = {", "_D = {"))
x = _D['SOXL 가상 1994~'][0]; soxi = sox.reindex(x.index).ffill()
AMT = [10, 10, 20, 40, 80, 160]; LV = [.15, .30, .45, .60, .75]
def run(start, extra_rule, extra=300):
    w = x[start:]; X = w.values; D = w.index
    p0 = X[0]; u = AMT[0] / p0; inv = AMT[0]; k = 1; ex = None; t6 = None; log = []
    for i in range(1, len(X)):
        p = X[i]
        while k < 6 and p <= p0 * (1 - LV[k - 1]):
            u += AMT[k] / p; inv += AMT[k]; k += 1
            if k == 6: t6 = (D[i], p)
        if ex is None and k == 6 and extra_rule(D[i], p, t6):
            u += extra / p; inv += extra; ex = (D[i].date(), round(soxi[D[i]] / soxi[:D[i]].max() - 1, 3))
        if p >= inv / u * 1.05:
            return dict(추가매수=ex, 단계6=t6[0].date() if t6 else None, 투입=inv, 청산=D[i].date(), 걸린해=round((D[i] - D[0]).days / 365, 1), 손익=round(u * p - inv))
        log.append(u * p - inv)
    return dict(추가매수=ex, 단계6=t6[0].date() if t6 else None, 투입=inv, 청산='미청산(2026-11)', 걸린해=round((D[-1] - D[0]).days / 365, 1),
                현재평가=round(u * X[-1]), 손익=round(u * X[-1] - inv), 최악=round(min(log)))
# 닷컴 사이클 시작일 찾기: 2000-03 고점 근처 사이클 (soxl6 결과상 2000년대 초 시작한 장기 사이클)
start = x['2000-03-01':'2000-03-31'].idxmax()
bottom = soxi['2002-01':'2003-03'].idxmin()
print('사이클 시작', start.date(), 'SOX 바닥', bottom.date(), 'SOX 고점대비', round(soxi[bottom] / soxi[:bottom].max() - 1, 3))
print('SOXL(가상) 시작→바닥', round(x[bottom] / x[start] - 1, 4))
cases = {'추가 없음': lambda d, p, t6: False,
         '바닥 날 정확히(사후)': lambda d, p, t6: d >= bottom,
         '6단계 후 SOXL 추가 −50%': lambda d, p, t6: p <= t6[1] * 0.5,
         '6단계 후 SOXL 추가 −75%': lambda d, p, t6: p <= t6[1] * 0.25,
         '6단계 후 SOXL 추가 −90%': lambda d, p, t6: p <= t6[1] * 0.10}
for nm, f in cases.items(): print(nm, run(start, f))
# 바닥에서 300만이 몇 년 뒤 얼마가 되나
for yrs in (1, 2, 5, 10):
    e = x[bottom:][x[bottom:].index <= bottom + pd.DateOffset(years=yrs)]
    print(f'바닥 300만 → {yrs}년 뒤 {300 * e.iloc[-1] / e.iloc[0]:,.0f}만 (SOX {soxi[e.index[-1]] / soxi[bottom] - 1:+.0%})')
print('--- 연속 운용(1994~)에서 닷컴 때 6단계까지 간 사이클에 300만 추가')
def cont(extra_rule, extra=300):
    X = x.values; D = x.index; i = 0
    while i < len(X) - 1:
        p0 = X[i]; u = AMT[0] / p0; inv = AMT[0]; k = 1; t6 = None; ex = None; s = i; worst = 0
        for j in range(i + 1, len(X)):
            p = X[j]
            while k < 6 and p <= p0 * (1 - LV[k - 1]):
                u += AMT[k] / p; inv += AMT[k]; k += 1
                if k == 6: t6 = (D[j], p)
            if ex is None and k == 6 and D[j] < pd.Timestamp('2004-01-01') and extra_rule(D[j], p, t6):
                u += extra / p; inv += extra; ex = (D[j].date(), f'SOX 고점대비 {soxi[D[j]] / soxi[:D[j]].max() - 1:.0%}')
            worst = min(worst, u * p - inv)
            if p >= inv / u * 1.05:
                if t6 and D[s] < pd.Timestamp('2003-01-01') and D[s] > pd.Timestamp('1999-12-31'):
                    return dict(사이클시작=D[s].date(), 단계6=t6[0].date(), 추가=ex, 투입=inv, 청산=D[j].date(), 걸린해=round((D[j] - D[s]).days / 365, 1), 최악평가손=round(worst), 손익=round(u * p * .999 - inv))
                i = j; break
        else:
            return dict(사이클시작=D[s].date(), 단계6=t6[0].date() if t6 else None, 추가=ex, 투입=inv, 청산='미청산', 걸린해=round((D[-1] - D[s]).days / 365, 1), 최악평가손=round(worst), 현재손익=round(u * X[-1] - inv))
for nm, f in cases.items(): print(nm, cont(f))
print('--- 전체 사이클 수집 후, 2001~2003에 6단계였던 긴 사이클')
def allc(extra_rule, extra=300):
    X = x.values; D = x.index; i = 0; out = []; used = False
    while i < len(X) - 1:
        p0 = X[i]; u = AMT[0] / p0; inv = AMT[0]; k = 1; t6 = None; ex = None; s = i; worst = 0; done = False
        for j in range(i + 1, len(X)):
            p = X[j]
            while k < 6 and p <= p0 * (1 - LV[k - 1]):
                u += AMT[k] / p; inv += AMT[k]; k += 1
                if k == 6: t6 = (D[j], p)
            if not used and ex is None and k == 6 and pd.Timestamp('2001-01-01') <= D[j] < pd.Timestamp('2004-01-01') and extra_rule(D[j], p, t6):
                u += extra / p; inv += extra; used = True; ex = (D[j].date(), f'SOX {soxi[D[j]] / soxi[:D[j]].max() - 1:.0%}')
            worst = min(worst, u * p - inv)
            if p >= inv / u * 1.05:
                out.append(dict(시작=D[s].date(), 단계6=t6[0].date() if t6 else None, 추가=ex, 투입=inv, 청산=D[j].date(), 걸린해=round((D[j] - D[s]).days / 365, 1), 최악평가손=round(worst), 손익=round(u * p * .999 - inv)))
                i = j; done = True; break
        if not done:
            out.append(dict(시작=D[s].date(), 단계6=t6[0].date() if t6 else None, 추가=ex, 투입=inv, 청산='미청산', 걸린해=round((D[-1] - D[s]).days / 365, 1), 최악평가손=round(worst), 손익=round(u * X[-1] - inv)))
            break
    return [o for o in out if (o['걸린해'] >= 1 or o['추가']) and str(o['시작']) < '2004']
for nm, f in cases.items(): print(nm, allc(f))
