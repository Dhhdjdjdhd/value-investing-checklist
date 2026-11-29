# 라오어 무한매수법(기본형) 백테스트 — SOXL·TQQQ (2026-11-28)
# 규칙(종가 기준 근사, 사전 고정):
#  - 사이클 시작: 계좌 전체(원금)를 40등분, 첫날 1회분 매수
#  - 매일: 종가 ≤ 평단 → 1회분(평단 LOC 0.5 + 큰수 LOC 0.5 둘 다 체결), 평단 < 종가 ≤ 평단×(1+목표) → 0.5회분(큰수 LOC만)
#  - 종가 ≥ 평단×(1+목표) → 전량 매도, 다음 날 새 사이클. 목표: TQQQ +10%, SOXL +12%
#  - 40회 소진 후: A) 매수 멈추고 목표가까지 보유  B) 쿼터 손절: 보유 1/4 종가 매도 → 10회분 재확보 후 계속
#  - 대기 현금: 3개월 국채 이자. 비용: 매매 1회 0.1%(수수료+슬리피지). 세금(해외 ETF 양도세 22%) 미반영
#  - 데이터: 실제 TQQQ·SOXL(2010~) / 가상 3배 = 지수 일간 수익률×3 − (보수 0.95% + 차입 2×국채금리)/252 (NDX 1986~, SOX 1994~)
import json, urllib.request, sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
OUT = r'E:/value-investing-checklist/물타기 백테스트/results/'
def get(sym, adj=True):
    u = f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=0&period2=1800000000&interval=1d'
    r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30))['chart']['result'][0]
    q = (r['indicators'].get('adjclose', [{}])[0].get('adjclose') if adj else None) or r['indicators']['quote'][0]['close']
    return pd.Series(q, index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna().groupby(level=0).last()
irx = get('^IRX'); spy = get('SPY'); ndx = get('^NDX', False); sox = get('^SOX', False)
rfa = irx.reindex(pd.date_range('1985-01-01', '2026-12-31', freq='D')).ffill().bfill() / 100
def synth(idx):
    r = idx.pct_change().dropna(); rf = rfa.reindex(r.index).values
    return (1 + 3 * r - (0.0095 + 2 * rf) / 252).cumprod()
DATA = {
    'TQQQ 실제 2010~': (get('TQQQ'), 0.10), 'SOXL 실제 2010~': (get('SOXL'), 0.12),
    'TQQQ 가상 1986~': (synth(ndx['1985-10':]), 0.10), 'SOXL 가상 1994~': (synth(sox['1994-05':]), 0.12),
}
FEE = 0.001

def run(px, tgt, mode):
    P = px.values; idx = px.index; rf = rfa.reindex(idx).values / 252
    cash = 1.0; sh = 0.0; inv = 0.0; T = 0; unit = 0; val = np.empty(len(P)); cyc = []; c0 = None; fresh = True
    for i in range(len(P)):
        p = P[i]
        if i: cash *= 1 + rf[i]
        if fresh:
            unit = cash / 40; c0 = (i, cash); a = unit; cash -= a; sh += a * (1 - FEE) / p; inv += a; T = 1; fresh = False
        else:
            avg = inv / sh
            if p >= avg * (1 + tgt):
                cash += sh * p * (1 - FEE); cyc.append((idx[c0[0]], idx[i], T, cash / c0[1] - 1)); sh = inv = 0; fresh = True
            elif T < 40:
                n = 1.0 if p <= avg else (0.5 if p <= avg * (1 + tgt) else 0)
                n = min(n, 40 - T); a = min(n * unit, cash)
                if a > 0: cash -= a; sh += a * (1 - FEE) / p; inv += a; T += n
            elif mode == 'B':  # 쿼터 손절
                q = sh / 4; cash += q * p * (1 - FEE); inv *= 0.75; sh -= q; T = 30
        val[i] = cash + sh * p
    return pd.Series(val, index=idx), cyc

def st(v):
    r = v.pct_change().dropna(); y = len(r) / 252
    return (v.iloc[-1] / v.iloc[0]) ** (1 / y) - 1, (v / v.cummax() - 1).min(), r.std() * np.sqrt(252)

rows = []; roll = []
for nm, (px, tgt) in DATA.items():
    base = nm.split()[0]
    for mode in ('A', 'B'):
        v, cyc = run(px, tgt, mode); c, m, vol = st(v)
        s = spy.reindex(px.index).ffill().dropna(); s = s[s.index >= px.index[0]]
        sc, sm, _ = st(s) if len(s) > 300 else (np.nan, np.nan, 0)
        hc, hm, _ = st(px)
        cy = pd.DataFrame(cyc, columns=['s', 'e', 'T', 'ret'])
        days = (cy.e - cy.s).dt.days if len(cy) else pd.Series(dtype=float)
        rows.append(dict(데이터=nm, 소진후=('보유' if mode == 'A' else '쿼터손절'), 기간=f'{px.index[0].year}~', CAGR=c * 100, MDD=m * 100,
                         SP_CAGR=sc * 100, SP_MDD=sm * 100, 그냥보유_CAGR=hc * 100, 그냥보유_MDD=hm * 100,
                         사이클=len(cy), 사이클중앙일=days.median() if len(days) else np.nan, 최장일=days.max() if len(days) else np.nan,
                         소진비율=(cy['T'] >= 40).mean() * 100 if len(cy) else np.nan))
        # 5년 롤링: 1억 기준 S&P 대비
        for d in pd.date_range(px.index[0], px.index[-1] - pd.DateOffset(years=5), freq='MS'):
            w = px[(px.index >= d) & (px.index < d + pd.DateOffset(years=5))]
            if len(w) < 1100: continue
            vv, _ = run(w, tgt, mode); sw = spy.reindex(w.index).ffill()
            if sw.isna().iloc[0]: continue
            roll.append(dict(데이터=nm, 소진후=mode, 시작=d, 전략=vv.iloc[-1], SP=sw.iloc[-1] / sw.iloc[0], MDD=(vv / vv.cummax() - 1).min()))
R = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(R.to_string(index=False, float_format=lambda x: f'{x:,.1f}'))
RL = pd.DataFrame(roll); RL['차이억'] = RL.전략 - RL.SP
print('\n== 5년 롤링 (원금 1억 기준, S&P 보유 대비, 억 원)')
print(RL.groupby(['데이터', '소진후']).agg(n=('차이억', 'size'), S_P이김=('차이억', lambda x: (x > 0).mean() * 100), 평균=('차이억', 'mean'),
      최악=('차이억', 'min'), 원금손실비율=('전략', lambda x: (x < 1).mean() * 100), 최악MDD=('MDD', 'min')).to_string(float_format=lambda x: f'{x:,.2f}'))
w = RL.loc[RL.groupby(['데이터', '소진후']).차이억.idxmin(), ['데이터', '소진후', '시작', '전략', 'SP']]
print('\n최악 시작월:\n', w.to_string(index=False))
R.to_csv(OUT + 'laoer.csv', index=False, encoding='utf-8-sig'); RL.to_csv(OUT + 'laoer_roll.csv', index=False, encoding='utf-8-sig')
