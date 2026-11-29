# 분할 진입 규칙: "고점 대비 d% 하락 시 매수, 안 오면 날짜에 매수"의 d를 어떻게 잡나 (2026-11-26, 사용자 질문)
# - 현금 1을 3등분. i번째 몫: 기준 지수가 '역대 고점 대비 d_i' 이상 빠지면 매수, 아니면 t0 + i×B개월(날짜 안전장치)에 매수
# - 대기 현금은 3개월 국채 금리. 평가는 t0 + 36개월 가치. 비교: 즉시 일시매수, 날짜만 분할(1/2/3×B개월)
# - 데이터: SPY 총수익(달러 1993~), SPY×원달러(원화 2004~, 360750과 같은 성격), ^GSPC 가격(달러 1950~, 배당 제외 보조)
import json, urllib.request, numpy as np, pandas as pd, sys
sys.stdout.reconfigure(encoding='utf-8')
def get(sym, adj=True):
    u = f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=-700000000&period2=1800000000&interval=1d'
    r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30))['chart']['result'][0]
    q = (r['indicators'].get('adjclose', [{}])[0].get('adjclose') if adj else None) or r['indicators']['quote'][0]['close']
    return pd.Series(q, index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna().groupby(level=0).last()
spy = get('SPY'); gspc = get('^GSPC', False); irx = get('^IRX'); fx = get('KRW=X'); fx = fx[(fx > 800) & (fx < 2000)]
SER = {'원화 S&P 2004~': (spy * fx.reindex(spy.index).ffill()).dropna()['2004':],
       '달러 S&P(SPY) 1993~': spy, '달러 S&P 가격 1950~': gspc['1950':]}
RULES = [('즉시 일시', None, 0), ('날짜만 1·2·3개월', (9, 9, 9), 1), ('날짜만 2·4·6개월', (9, 9, 9), 2)]
for B in (1, 2):
    for d in [(.05, .10, .15), (.10, .15, .20), (.10, .20, .30), (.15, .20, .25), (.20, .25, .30)]:
        RULES.append((f'-{int(d[0]*100)}/-{int(d[1]*100)}/-{int(d[2]*100)}% 또는 {B}·{2*B}·{3*B}개월', d, B))
out = []
for nm, s in SER.items():
    rf = (irx.reindex(s.index).ffill().fillna(3) / 100 / 252)
    cashg = (1 + rf).cumprod()
    ath = s.cummax(); dd = (s / ath - 1).values; P = s.values; idx = s.index
    starts = pd.date_range(idx[0] + pd.DateOffset(years=1), idx[-1] - pd.DateOffset(months=36), freq='MS')
    for lab, d, B in RULES:
        res = []; ddstart = []; waited = []
        for t0 in starts:
            i0 = idx.searchsorted(t0); iend = idx.searchsorted(t0 + pd.DateOffset(months=36))
            if iend >= len(idx): continue
            if d is None:
                v = P[iend] / P[i0]; w = 0
            else:
                v = 0; w = 0
                for k in range(3):
                    ib = idx.searchsorted(t0 + pd.DateOffset(months=(k + 1) * B))
                    hit = np.where(dd[i0:ib] <= -d[k])[0]
                    ib2 = i0 + hit[0] if len(hit) else ib
                    cash = cashg.iloc[ib2] / cashg.iloc[i0]
                    v += (1 / 3) * cash * P[iend] / P[ib2]; w += (ib2 - i0) / 3
            lump = P[iend] / P[i0]
            res.append((v, lump)); ddstart.append(dd[i0]); waited.append(w)
        r = np.array(res); ds = np.array(ddstart)
        rel = r[:, 0] / r[:, 1] - 1
        m = ds <= -0.08  # 지금처럼 이미 고점 대비 8% 이상 빠진 상태에서 시작
        out.append(dict(데이터=nm, 규칙=lab, 표본=len(r), 평균_vs일시=rel.mean() * 100, 일시보다나음=(rel > 0).mean() * 100,
                        최악_vs일시=rel.min() * 100, 최고_vs일시=rel.max() * 100, 평균대기일=np.mean(waited) * 365 / 252,
                        지금같은상태_vs일시=rel[m].mean() * 100 if m.sum() else np.nan, 지금같은상태_n=int(m.sum())))
R = pd.DataFrame(out); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 40)
R.to_csv('../results/dd_entry.csv', index=False, encoding='utf-8-sig')
print(R.to_string(index=False, float_format=lambda x: f'{x:,.2f}'))
