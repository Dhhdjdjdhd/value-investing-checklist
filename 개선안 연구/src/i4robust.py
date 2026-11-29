import sys; sys.stdout.reconfigure(encoding='utf-8')
src = open('ideas.py', encoding='utf-8').read().split("R = {'S&P 보유'")[0]
exec(src)
def stats(v):
    rr = v.pct_change().dropna(); y = len(rr) / 252
    return ((v.iloc[-1] / v.iloc[0]) ** (1 / y) - 1) * 100, (v / v.cummax() - 1).min() * 100
base = run(lambda i, e: 1.0)
def show(lab, v):
    out = [lab]
    for a, b in [('1950', '2026'), ('1950', '1969'), ('1970', '1989'), ('1990', '2009'), ('2010', '2026')]:
        c, m = stats(v[a:b]); bc, bm = stats(base[a:b]); out.append(f"{c-bc:+.2f}/{m-bm:+.1f}")
    print(' | '.join(out))
print('규칙 | 전체 | 50~69 | 70~89 | 90~09 | 10~26   (S&P 대비 CAGR%p / MDD%p)')
for th in (-0.15, -0.20, -0.25, -0.30):
    for L in (1.3, 1.5, 2.0):
        show(f'{th:.0%} {L}배', run(dipL(L, th, True)))
# 2배 ETF로 구현: 노출 1.5 = 절반 2x ETF. 2x ETF 보수 0.9%/년 추가(해당 몫), 차입은 ETF 내부 국채+0.3%p로 근사
BOR_bak = BOR
BOR = (0.003 + 0.009 * 2) / 252  # 초과 노출 0.5당: 내부차입 스프레드 + 보수(2x ETF 몫 0.5×2=1.0 의 0.9%) 근사
show('-20% 1.5배 (2x ETF 구현 근사)', run(dipL(1.5, -0.20, True)))
