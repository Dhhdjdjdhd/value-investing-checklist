# 사다리 한도를 키우면? (SOX, 선택안 규칙, 4억 기준 한도 5천만/1억/2억/3억)
import warnings; warnings.filterwarnings('ignore')
exec(open('design.py', encoding='utf-8').read().split('# 1) 학습')[0])
import numpy as np
NM='NDX'
best = (0.3, 1.0, 2.0, 5, 0.2)
full = frame(NM, '1996-01-01', '2026-12-31')
sp = stats(full.s / full.s.iloc[0])
print(f'S&P만: CAGR {sp["CAGR"]*100:.2f}% 샤프 {sp["Sharpe"]:.3f} MDD {sp["MDD"]*100:.1f}%')
for cap in (0.5, 1, 2, 3):
    Bud = cap / 4
    v, w, c, dp, k = sim(full, *best, Bud=Bud); st = stats(v)
    v2, *_ = sim(full['2011':], *best, Bud=Bud); st2 = stats(v2)
    # 사다리 평가손 최악 (포트폴리오 대비)
    X, S, Vv = full.x.values, full.s.values, full.v.values
    rl = []; ds = []
    for d in pd.date_range(full.index[0], '2021-11-01', freq='MS'):
        df = full[(full.index >= d) & (full.index < d + pd.Timedelta(days=1826))]
        if len(df) < 1100: continue
        vv, *_ = sim(df, *best, Bud=Bud); rl.append((vv.iloc[-1] - df.s.iloc[-1] / df.s.iloc[0]) * 4e8); ds.append(d)
    rl = np.array(rl); print('  최악 시작월', ds[int(rl.argmin())].date(), ' 이긴 비율 2000년 이후 시작', round(float((rl[[d.year>=2003 for d in ds]]>0).mean())*100))
    # 2008 사다리 손실: 2007-07-17 시작 사이클을 금액으로
    print(f'한도 {cap}억: 전체 CAGR {st["CAGR"]*100:.2f}% 샤프 {st["Sharpe"]:.3f} MDD {st["MDD"]*100:.1f}% | 2011~ CAGR {st2["CAGR"]*100:.2f}% MDD {st2["MDD"]*100:.1f}% | 평균 SOX비중 {w.mean()*100:.1f}% 최대 {w.max()*100:.1f}% | 5년롤링 이김 {(rl>0).mean()*100:.0f}% 평균 {rl.mean()/1e4:+,.0f}만 최악 {rl.min()/1e4:+,.0f}만 중앙 {np.median(rl)/1e4:+,.0f}만')
