# 요인 ETF vs SPY (각 ETF 상장일 이후 같은 기간, 배당 포함 adjclose, 달러)
import json, urllib.request, sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
def get(sym):
    u = f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=0&period2=1800000000&interval=1d'
    r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30))['chart']['result'][0]
    return pd.Series(r['indicators']['adjclose'][0]['adjclose'], index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna().groupby(level=0).last()
spy = get('SPY')
E = {'RSP 동일가중': 'RSP', 'QUAL 퀄리티': 'QUAL', 'MTUM 모멘텀': 'MTUM', 'USMV 저변동': 'USMV', 'SPLV 저변동': 'SPLV', 'VTV 대형가치': 'VTV',
     'IJS 소형가치': 'IJS', 'AVUV 소형가치(액티브)': 'AVUV', 'SCHD 배당': 'SCHD', 'VXUS 미국외': 'VXUS', 'QQQ 나스닥100': 'QQQ', 'BRK-B 버크셔': 'BRK-B'}
def st(v):
    y = (v.index[-1] - v.index[0]).days / 365.25
    return ((v.iloc[-1] / v.iloc[0]) ** (1 / y) - 1) * 100, (v / v.cummax() - 1).min() * 100
rows = []
for k, s in E.items():
    x = get(s); a = pd.concat([x, spy], axis=1).dropna(); a = a[a.index >= max(a.index[0], pd.Timestamp('1999-01-01'))]
    c, m = st(a.iloc[:, 0]); sc, sm = st(a.iloc[:, 1])
    rows.append(dict(ETF=k, 시작=a.index[0].year, CAGR=c, SPY=sc, 차이=c - sc, MDD=m, SPY_MDD=sm))
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
