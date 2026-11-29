# 물타기 '파는 방법' 비교 (2026-11-29) — 사는 규칙은 고정, 파는 규칙만 바꿈
#  - 사기: 기존 선택안 그대로(간격 0.3σ·k, 금액 1:2:4:8:16, 사다리 최대 = 포트폴리오 12.5% = 4억 중 5,000만, 나머지는 S&P)
#  - 팔기 후보(사전 고정):
#    base  평단 +0.2σ에 전량 (기존)
#    sig4/sig6  평단 +0.4σ / +0.6σ에 전량
#    fix10/fix20/fix30  평단 +10/20/30%에 전량
#    p0    사이클 시작가 회복(그리고 +0.2σ 이상)에 전량
#    trail 평단 +0.2σ 닿은 뒤 고점 대비 −0.25σ / −0.5σ 빠지면 전량 (바닥: 평단 +0.1σ)
#    half  +0.2σ에 절반, 나머지 절반은 고점 대비 −0.5σ 트레일링 (바닥: 평단)
#    ma200 +0.2σ 닿은 뒤 200일선 아래로 닫히면 전량 (바닥: 평단 +0.1σ)
#  - 파는 중(트레일링 대기)엔 새로 사지 않음. 전량 팔면 다음 날 새 사이클
import sys; sys.stdout.reconfigure(encoding='utf-8')
exec(open('design.py', encoding='utf-8').read().split('# 1) 학습')[0])
a, p, m, n = 0.3, 1.0, 2.0, 5

def simx(df, mode):
    X, S, Vv = df.x.values, df.s.values, df.v.values
    ma = pd.Series(X).rolling(200, min_periods=1).mean().values
    su, xu, inv = 1 / S[0], 0.0, 0.0
    val = np.empty(len(X)); cyc = []; st = {}
    def start(i):
        sig = Vv[i]; V = su * S[i] + xu * X[i]
        st.update(lv=[a * sig * j ** p for j in range(1, n)], sig=sig, amts=B * V * m ** np.arange(n) / (m ** np.arange(n)).sum(),
                  p0=X[i], k=0, on=False, pk=0, half=False, t0=i, cost=0.0, proc=0.0)
        buy(i)
    def buy(i):
        nonlocal su, xu, inv
        amt = min(st['amts'][st['k']], su * S[i]); su -= amt / S[i]; xu += amt * (1 - 2 * C) / X[i]; inv += amt; st['k'] += 1; st['cost'] += amt
    def sell(i, frac):
        nonlocal su, xu, inv
        q = xu * frac; g = q * X[i] * (1 - 2 * C); su += g / S[i]; st['proc'] += g; xu -= q; inv *= (1 - frac)
    start(0)
    for i in range(len(X)):
        if i > 0:
            px = X[i]; sg = st['sig']
            avg = (inv / xu) if xu > 0 else st['avgfix']
            if not st['half']: st['avgfix'] = avg
            hit = px >= avg * (1 + 0.2 * sg)
            done = False
            if mode in ('base', 'sig4', 'sig6', 'fix10', 'fix20', 'fix30', 'p0'):
                t = {'base': 0.2 * sg, 'sig4': 0.4 * sg, 'sig6': 0.6 * sg, 'fix10': .10, 'fix20': .20, 'fix30': .30}.get(mode)
                if mode == 'p0': done = px >= max(st['p0'], avg * (1 + 0.2 * sg))
                else: done = px >= avg * (1 + t)
            else:
                if not st['on'] and hit:
                    st['on'] = True; st['pk'] = px
                    if mode == 'half': sell(i, 0.5); st['half'] = True
                if st['on']:
                    st['pk'] = max(st['pk'], px)
                    if mode in ('trail25', 'trail50'):
                        tr = (0.25 if mode == 'trail25' else 0.5) * sg
                        done = px <= max(st['pk'] * (1 - tr), avg * (1 + 0.1 * sg))
                    elif mode == 'half':
                        done = px <= max(st['pk'] * (1 - 0.5 * sg), st['avgfix'])
                    elif mode == 'ma200':
                        done = px < ma[i] or px <= avg * (1 + 0.1 * sg)
            if done:
                sell(i, 1.0); xu = 0; inv = 0
                cyc.append(dict(s=df.index[st['t0']], e=df.index[i], k=st['k'], pnl=st['proc'] - st['cost']))
                start(i)
            elif not st['on'] and st['k'] < n and px <= st['p0'] * (1 - st['lv'][st['k'] - 1]):
                buy(i)
        val[i] = su * S[i] + xu * X[i]
    return pd.Series(val, index=df.index), pd.DataFrame(cyc)

MODES = ['base', 'sig4', 'sig6', 'fix10', 'fix20', 'fix30', 'p0', 'trail25', 'trail50', 'half', 'ma200']
pd.set_option('display.width', 250)
res = []; roll = []
for nm in ('SOX', 'NDX', 'XLK'):
    full = frame(nm, '1996-01-01', '2026-12-31'); spv = full.s / full.s.iloc[0]
    for md in MODES:
        v, cy = simx(full, md); s = stats(v); d = (cy.e - cy.s).dt.days
        res.append(dict(자산=nm, 매도=md, CAGR=s['CAGR'] * 100, MDD=s['MDD'] * 100, SP_CAGR=stats(spv)['CAGR'] * 100,
                        사이클=len(cy), 평균일=d.mean(), 최장일=d.max(), 사이클손실=(cy.pnl < 0).sum(),
                        최종억=v.iloc[-1] * 4))
    for dt in pd.date_range(full.index[0], '2021-11-01', freq='MS'):
        df = full[(full.index >= dt) & (full.index < dt + pd.Timedelta(days=1826))]
        if len(df) < 1100: continue
        sp = df.s.iloc[-1] / df.s.iloc[0]
        for md in MODES:
            v, _ = simx(df, md)
            roll.append(dict(자산=nm, 매도=md, 시작=dt, 차이만=(v.iloc[-1] - sp) * 4e4))
    print(nm, 'done', flush=True)
Rz = pd.DataFrame(res); RL = pd.DataFrame(roll)
g = RL.groupby(['자산', '매도']).차이만.agg(S_P이김=lambda x: (x > 0).mean() * 100, 평균='mean', 중앙='median', 최악='min')
Rz = Rz.merge(g.reset_index(), on=['자산', '매도'])
print(Rz.to_string(index=False, float_format=lambda x: f'{x:,.1f}'))
Rz.to_csv(OUT + 'exitvar.csv', index=False, encoding='utf-8-sig'); RL.to_csv(OUT + 'exitvar_roll.csv', index=False, encoding='utf-8-sig')
# 기간별(SOX): 1996~2010 / 2011~
for per, a0, a1 in [('1996~2010', '1996-01-01', '2010-12-31'), ('2011~', '2011-01-01', '2026-12-31')]:
    df = frame('SOX', a0, a1); spv = df.s / df.s.iloc[0]
    print(per, ' '.join(f"{md}:{(simx(df, md)[0].iloc[-1] - spv.iloc[-1]) * 4e4:,.0f}" for md in MODES))
