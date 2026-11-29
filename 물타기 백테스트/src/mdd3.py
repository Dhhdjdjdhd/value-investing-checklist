import warnings; warnings.filterwarnings('ignore')
exec(open('design.py', encoding='utf-8').read().split('# 1) 학습')[0])
best = (0.3, 1.0, 2.0, 5, 0.2)
full = frame('SOX', '1996-01-01', '2026-12-31')
v, w, *_ = sim(full, *best, Bud=0.75)
p = v['2007':'2010']; pk = p['2007':'2008-06'].idxmax(); tr = (p / p.cummax()).idxmin()
sp = full.s; sx = full.x
print('peak', pk.date(), 'trough', tr.date(), 'MDD %.1f%%' % ((p[tr] / p[pk] - 1) * 100))
print('S&P same dates %.1f%%' % ((sp[tr] / sp[pk] - 1) * 100), 'SOX same dates %.1f%%' % ((sx[tr] / sx[pk] - 1) * 100))
ws = pd.Series(w, index=full.index)
for d in ['2007-10-09', '2008-01-22', '2008-06-30', '2008-09-30', '2008-11-20', '2009-03-09', '2009-06-30']:
    d = full.index[full.index.get_indexer([pd.Timestamp(d)], method='nearest')[0]]
    print(d.date(), 'SOX비중 %.0f%%' % (ws[d] * 100), '포트 %.1f%%' % ((v[d] / v[pk] - 1) * 100), 'S&P %.1f%%' % ((sp[d] / sp[pk] - 1) * 100), 'SOX %.1f%%' % ((sx[d] / sx[pk] - 1) * 100))
print('SOX 저점', sx['2008':'2009'].idxmin().date(), 'S&P 저점', sp['2008':'2009'].idxmin().date())
