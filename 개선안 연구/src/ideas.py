# 개선안 연구 (2026-11-29) — S&P 보유를 조금이라도 낫게 할 '아직 안 해 본' 규칙들. 규칙은 결과 보기 전에 고정.
#  데이터: ^GSPC 일간(1950~) + 배당(Shiller D/P, 2023-09 이후 연 1.3% 가정) = 총수익 근사, 현금 = 3개월 국채(TB3MS)
#  비용: 비중 바꿀 때 편도 0.1%, 차입 = 국채 + 1%p. 세금·환율 미반영(달러 기준)
#  I1 핼러윈(11~4월 주식, 5~10월 현금)  I2 터닝오브먼스(월말 1일+월초 3일만 주식)
#  I3 하락 레버리지: 고점 대비 −20% 이하가 되면 1.5배, 신고가 회복 시 1배  (I3b 2배, I3c −30% 기준)
#  I4 I3 + 200일선 위일 때만 레버리지(반등 확인 후)
#  I5 대기자금: 90% 주식 + 10% 현금 → −20% 되면 현금 전부 투입, 신고가 회복 시 다시 10% 현금
import json, urllib.request, sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
OUT = r'E:/value-investing-checklist/개선안 연구/results/'
def get(sym, adj=True):
    u = f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=-1500000000&period2=1800000000&interval=1d'
    r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30))['chart']['result'][0]
    q = (r['indicators'].get('adjclose', [{}])[0].get('adjclose') if adj else None) or r['indicators']['quote'][0]['close']
    return pd.Series(q, index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna().groupby(level=0).last()
px = get('^GSPC', False); px = px[px.index >= '1950-01-01']
sh = pd.read_excel(r'E:/value-investing-checklist/대안전략 연구/data/shiller/ie_data.xls', sheet_name='Data', header=7)
sh = sh[pd.to_numeric(sh.Date, errors='coerce').notna()].copy()
sh['m'] = pd.to_datetime(sh.Date.astype(float).map(lambda x: f"{int(x)}-{round((x - int(x)) * 100):02d}-01"))
dy = (pd.to_numeric(sh.D, errors='coerce') / pd.to_numeric(sh.P, errors='coerce')).set_axis(sh.m).dropna()
dy = dy[dy.index <= '2023-08-01']
tb = pd.read_csv(r'E:/value-investing-checklist/시장상태 예측 연구/data/fred_TB3MS.csv', index_col=0, parse_dates=True).TB3MS / 100
days = px.index
dyd = dy.reindex(days, method='ffill').fillna(0.013); dyd[days > '2023-08-31'] = 0.013
rf = tb.reindex(days, method='ffill').values / 252
r = np.array((px.pct_change().fillna(0) + dyd / 252).values, dtype=float); r[0] = 0
tr = pd.Series(np.cumprod(1 + r), index=days)
ath = tr.cummax(); dd = (tr / ath - 1).values
ma200 = tr.rolling(200).mean().values
C = 0.001; BOR = 0.01 / 252

def run(expo_fn, cash_rule=None):
    """expo: 다음날 적용 주식 노출(0~2). 노출>1이면 차입 비용."""
    v = np.empty(len(r)); v[0] = 1; e = expo_fn(0, 1.0); st = {'e': e}
    for i in range(1, len(r)):
        e = st['e']
        g = e * r[i] + (1 - e) * rf[i] - (max(e - 1, 0) * BOR)
        v[i] = v[i - 1] * (1 + g)
        ne = expo_fn(i, e)
        if ne != e: v[i] *= 1 - C * abs(ne - e)
        st['e'] = ne
    return pd.Series(v, index=days)

mon = days.month.values
# 월초/월말 영업일 위치
ym = days.to_period('M'); pos = pd.Series(1, index=days).groupby(ym).cumsum().values
last = (pd.Series(ym).shift(-1) != pd.Series(ym)).values
def halloween(i, e): return 1.0 if mon[min(i + 1, len(mon) - 1)] in (11, 12, 1, 2, 3, 4) else 0.0
def tom(i, e):  # 다음 날이 월말 마지막 영업일이거나 월초 1~3일이면 주식
    j = min(i + 1, len(r) - 1); return 1.0 if (last[j] or pos[j] <= 3) else 0.0
def dipL(L, th, need_ma=False):
    def f(i, e):
        if e > 1 and dd[i] >= 0: return 1.0
        trig = dd[i] <= th and (not need_ma or (not np.isnan(ma200[i]) and tr.values[i] > ma200[i]))
        if e > 1 and need_ma: return L if trig or dd[i] < 0 and tr.values[i] > ma200[i] else 1.0
        return L if (e > 1 or trig) else 1.0
    return f
def powder(i, e):
    if e >= 1 and dd[i] >= 0: return 0.9
    if dd[i] <= -0.20: return 1.0
    return e
R = {'S&P 보유': run(lambda i, e: 1.0), 'I1 핼러윈': run(halloween), 'I2 터닝오브먼스': run(tom),
     'I3 −20%→1.5배': run(dipL(1.5, -0.20)), 'I3b −20%→2배': run(dipL(2.0, -0.20)), 'I3c −30%→1.5배': run(dipL(1.5, -0.30)),
     'I4 −20%+200일선→1.5배': run(dipL(1.5, -0.20, True)), 'I5 대기자금 10%': run(powder), '참고: 늘 1.2배': run(lambda i, e: 1.2)}
def stats(v):
    rr = v.pct_change().dropna(); y = len(rr) / 252; ex = rr - rf[1:len(rr) + 1]
    return dict(CAGR=((v.iloc[-1] / v.iloc[0]) ** (1 / y) - 1) * 100, MDD=(v / v.cummax() - 1).min() * 100, Sharpe=ex.mean() / ex.std() * np.sqrt(252))
rows = []; base = R['S&P 보유']
for k, v in R.items():
    row = dict(규칙=k)
    for per, a, b in [('전체1950~', '1950', '2026'), ('1950~89', '1950', '1989'), ('1990~', '1990', '2026')]:
        s = stats(v[a:b] / v[a:b].iloc[0]); row.update({f'{per} CAGR': s['CAGR'], f'{per} MDD': s['MDD'], f'{per} Sh': s['Sharpe']})
    m = v.resample('ME').last(); bm = base.resample('ME').last()
    d10 = (m.shift(-120) / m) / (bm.shift(-120) / bm) - 1
    row['10년 이김%'] = (d10.dropna() > 0).mean() * 100; row['10년 최악%'] = d10.min() * 100
    rows.append(row)
T = pd.DataFrame(rows); pd.set_option('display.width', 300)
print(T.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
T.to_csv(OUT + 'ideas.csv', index=False, encoding='utf-8-sig')
# 레버리지 구간 기록
f = dipL(1.5, -0.20); e = 1.0; ev = []
for i in range(len(r)):
    ne = f(i, e)
    if ne != e: ev.append((days[i].date(), ne))
    e = ne
print('I3 레버리지 켜짐/꺼짐:', ev)
