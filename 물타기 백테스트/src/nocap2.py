import sys; sys.stdout.reconfigure(encoding='utf-8')
src = open('nocap.py', encoding='utf-8').read().split('pd.set_option')[0]
src = src.replace("        st['peak'] = max(st['peak'], inv)", "        st['peak'] = max(st['peak'], inv); DB.append((df.index[i], debt, inv, val[i]))")
DB = []
exec(src)
for nm in ('SOX', 'NDX'):
    DB.clear(); full = frame(nm, '1996-01-01', '2026-12-31'); simn(full)
    d = pd.DataFrame(DB, columns=['d', 'debt', 'inv', 'val']).set_index('d')
    x = d['2007':'2009']; i = x.debt.idxmax()
    print(nm, '최대 빚', i.date(), f"{x.debt.max()*4e4:,.0f}만 (4억 시작 기준 스케일; 그때 순자산 {x.val[i]*4e4:,.0f}만, 사다리 투입 {x.inv[i]*4e4:,.0f}만)")
    print('  2000~2003 최대 투입', f"{d['2000':'2003'].inv.max()*4e4:,.0f}만", '빚', f"{d['2000':'2003'].debt.max()*4e4:,.0f}만")
    print('  비율: 빚/순자산', f"{x.debt[i]/x.val[i]*100:.0f}%", '사다리/순자산', f"{x.inv[i]/x.val[i]*100:.0f}%", '빚 있던 날', (d.debt>0).sum())
