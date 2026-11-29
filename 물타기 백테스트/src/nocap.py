# 한도 없는 2배 물타기 (2026-11-29) — 1단계 = 포트폴리오의 0.403%(4억이면 161만), 이후 2배씩 무제한
#  매수선: 1~5단계 기존과 같음(시작가 × (1 − 0.3σ·k)), 6단계부터 직전 선 × (1 − 0.3σ)
#  돈: S&P에서 빼서 사고, S&P가 바닥나면 외부 돈(빚)으로 친다. 목표 평단 +0.2σ 전량 → S&P 복귀
import sys; sys.stdout.reconfigure(encoding='utf-8')
exec(open('design.py', encoding='utf-8').read().split('# 1) 학습')[0])
U = 0.125 / 31
def simn(df, cap=None):
    X, S, Vv = df.x.values, df.s.values, df.v.values
    su, xu, inv, debt = 1 / S[0], 0.0, 0.0, 0.0
    val = np.empty(len(X)); cyc = []; st = {}
    def line(k):
        sig = st['sig']
        if k <= 4: return st['p0'] * (1 - 0.3 * sig * k)
        return line(4) * (1 - 0.3 * sig) ** (k - 4)
    def start(i):
        V = su * S[i] + xu * X[i] - debt
        st.update(sig=Vv[i], p0=X[i], u=U * V, k=0, t0=i, cost=0.0, peak=0.0); buy(i)
    def buy(i):
        nonlocal su, xu, inv, debt
        amt = st['u'] * 2 ** st['k']
        if cap and st['k'] >= cap: return
        have = su * S[i]
        if amt > have: debt += amt - have; su = 0
        else: su -= amt / S[i]
        xu += amt * (1 - 2 * C) / X[i]; inv += amt; st['k'] += 1; st['cost'] += amt
    start(0)
    for i in range(len(X)):
        if i > 0:
            px = X[i]
            if px >= inv / xu * (1 + 0.2 * st['sig']):
                g = xu * px * (1 - 2 * C); pay = min(g, debt); debt -= pay; su += (g - pay) / S[i]
                cyc.append(dict(s=df.index[st['t0']], e=df.index[i], k=st['k'], cost=st['cost'] / st['u'] * U))
                xu = 0; inv = 0; start(i)
            elif (cap is None or st['k'] < cap) and px <= line(st['k']):
                buy(i)
        val[i] = su * S[i] + xu * X[i] - debt
        st['peak'] = max(st['peak'], inv)
    tot = su * S[-1] + xu * X[-1]
    return pd.Series(val, index=df.index), pd.DataFrame(cyc), st, inv, debt
pd.set_option('display.width', 250)
for nm in ('SOX', 'NDX'):
    full = frame(nm, '1996-01-01', '2026-12-31')
    v, cy, stt, inv, debt = simn(full); s = stats(v.clip(lower=1e-9)); sp = stats(full.s / full.s.iloc[0])
    print(f"\n== {nm} 1996~ 한도없음: CAGR {s['CAGR']*100:.2f}% MDD {s['MDD']*100:.1f}% (S&P {sp['CAGR']*100:.2f}% {sp['MDD']*100:.1f}%) 최종 {v.iloc[-1]*4:.1f}억 vs S&P {full.s.iloc[-1]/full.s.iloc[0]*4:.1f}억 사이클 {len(cy)} 지금 {stt['k']}단계 진행중")
    big = cy.sort_values('k', ascending=False).head(6)
    big['투입(4억기준,만)'] = big.cost * 4e4
    print(big.assign(일=(big.e - big.s).dt.days).to_string(index=False))
    print('단계 분포:', cy.k.value_counts().sort_index().to_dict())
    rows = []
    for dt in pd.date_range(full.index[0], '2021-11-01', freq='MS'):
        df = full[(full.index >= dt) & (full.index < dt + pd.Timedelta(days=1826))]
        if len(df) < 1100: continue
        spv = df.s.iloc[-1] / df.s.iloc[0]
        for lab, cp in (('5단계', 5), ('무제한', None)):
            vv, c2, s2, iv, db = simn(df, cp)
            # 기간 중 최대 투입액(사다리에 들어간 돈) 추적
            rows.append(dict(규칙=lab, 시작=dt, 차이=(vv.iloc[-1] - spv) * 4e4, 최대단계=max([s2['k']] + c2.k.tolist()) if len(c2) else s2['k'],
                             MDD=(vv / vv.cummax() - 1).min() * 100, 끝빚=db * 4e4))
    R = pd.DataFrame(rows)
    print(R.groupby('규칙').agg(n=('차이', 'size'), 이김=('차이', lambda x: (x > 0).mean() * 100), 평균=('차이', 'mean'), 최악=('차이', 'min'),
          최대단계=('최대단계', 'max'), 최악MDD=('MDD', 'min'), 빚남은경우=('끝빚', lambda x: (x > 0).mean() * 100)).to_string(float_format=lambda x: f'{x:,.1f}'))
    w = R[R.규칙 == '무제한'].nsmallest(3, '차이'); print(w.to_string(index=False, float_format=lambda x: f'{x:,.0f}'))
