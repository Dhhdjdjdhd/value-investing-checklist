import sys; sys.stdout.reconfigure(encoding='utf-8')
exec(open('design.py', encoding='utf-8').read().split('# 1) 학습')[0])
for nm in ('SOX', 'NDX'):
    full = frame(nm, '1996-01-01', '2026-12-31')
    for n in (5, 7, 10):
        for m in (2.0, 1.5, 1.0):
            v, w, cyc, dp, k = sim(full, 0.3, 1.0, m, n, 0.2); s = stats(v)
            diffs = []
            for dt in pd.date_range(full.index[0], '2021-11-01', freq='3MS'):
                df = full[(full.index >= dt) & (full.index < dt + pd.Timedelta(days=1826))]
                if len(df) < 1100: continue
                vv, *_ = sim(df, 0.3, 1.0, m, n, 0.2); diffs.append((vv.iloc[-1] - df.s.iloc[-1] / df.s.iloc[0]) * 4e4)
            d = np.array(diffs)
            print(f"{nm} {n}단계 x{m}: 1단계={12.5/((m**np.arange(n)).sum()):.2f}%(={5000/((m**np.arange(n)).sum()):.0f}만) 마지막선=-{min(0.3*(n-1),0.9):.1f}σ | CAGR {s['CAGR']*100:.2f} MDD {s['MDD']*100:.1f} 평균단계 {dp:.2f} | 5년: 이김 {(d>0).mean()*100:.0f}% 평균 {d.mean():,.0f}만 최악 {d.min():,.0f}만")
