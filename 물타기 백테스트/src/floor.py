# 간격 최소값(floor) 보완안: k단계 매수선 = 시작가 × (1 − max(0.3σ, g)·k). 목표는 0.2σ 그대로.
# 2008년을 보고 만든 사후 보완이므로 2011~ 구간과 다른 대상(NDX, MSFT)에서도 확인한다.
import warnings; warnings.filterwarnings('ignore')
exec(open('design.py', encoding='utf-8').read().split('# 1) 학습')[0])
import numpy as np
A['MSFT'] = get('MSFT')
def simf(df, g, Bud, n=5, m=2.0, a=0.3, b=0.2):
    X, S, Vv = df.x.values, df.s.values, df.v.values
    su, xu, inv = 1 / S[0], 0.0, 0.0; val = np.empty(len(X)); w = np.empty(len(X)); worst = 0.0
    def start(i):
        nonlocal su, xu, inv, lv, amts, tgt, p0, k
        V = su * S[i] + xu * X[i]; sig = Vv[i]; step = max(a * sig, g)
        lv = [min(step * j, 0.9) for j in range(1, n)]; tgt = b * sig
        amts = Bud * V * m ** np.arange(n) / (m ** np.arange(n)).sum(); p0 = X[i]; k = 0; buy(i)
    def buy(i):
        nonlocal su, xu, inv, k
        amt = min(amts[k], su * S[i]); su -= amt / S[i]; xu += amt * (1 - 2 * C) / X[i]; inv += amt; k += 1
    lv = amts = None; tgt = 0; p0 = X[0]; k = 0
    start(0)
    for i in range(len(X)):
        if i > 0:
            px = X[i]
            if px >= inv / xu * (1 + tgt):
                su += xu * px * (1 - 2 * C) / S[i]; xu = 0; inv = 0; start(i)
            elif k < n and px <= p0 * (1 - lv[k - 1]): buy(i)
        val[i] = su * S[i] + xu * X[i]; w[i] = xu * X[i] / val[i]
        worst = min(worst, (xu * X[i] - inv) / val[i])
    return pd.Series(val, index=df.index), w, worst
rows = []
for nm in ('SOX', 'NDX', 'MSFT'):
    full = frame(nm, '1996-01-01', '2026-12-31')
    for cap in (0.5, 3):
        for g in (0, 0.08, 0.10, 0.12, 0.15):
            Bud = cap / 4
            v, w, worst = simf(full, g, Bud); st = stats(v)
            v2, *_ = simf(full['2011':], g, Bud); st2 = stats(v2)
            v08, w08, wr08 = simf(full['2007-01':'2011-06'], g, Bud)
            rl = []
            for d in pd.date_range(full.index[0], '2021-11-01', freq='MS'):
                df = full[(full.index >= d) & (full.index < d + pd.Timedelta(days=1826))]
                if len(df) < 1100: continue
                vv, *_ = simf(df, g, Bud); rl.append((vv.iloc[-1] - df.s.iloc[-1] / df.s.iloc[0]) * 4e8)
            rl = np.array(rl)
            rows.append(dict(대상=nm, 한도=f'{cap}억', 최소간격=f'{int(g*100)}%', CAGR=st['CAGR'] * 100, 샤프=st['Sharpe'], MDD=st['MDD'] * 100,
                             CAGR_2011=st2['CAGR'] * 100, 최대비중=w.max() * 100, 사다리최악=worst * 100, MDD_0711=stats(v08)['MDD'] * 100,
                             이긴비율=(rl > 0).mean() * 100, 평균만=rl.mean() / 1e4, 최악만=rl.min() / 1e4))
R = pd.DataFrame(rows); R.to_csv(OUT + 'floor.csv', index=False)
pd.set_option('display.width', 250)
print(R.to_string(index=False, float_format=lambda x: f'{x:,.2f}'))
