# 무한(단계 늘리기) 물타기를 1배 지수로 (2026-11-29)
#  A) 라오어식 40등분(SOX·NDX 1배 지수, 계좌 전체, 목표 +10%/+12%, 대기현금 국채이자)
#  B) 우리 사다리 단계 수 5/7/10 (간격 0.3σ·k, 2배씩, 한도 5,000만/4억)
import sys; sys.stdout.reconfigure(encoding='utf-8')
src = open('laoer.py', encoding='utf-8').read().split('rows = []')[0]
exec(src)
for nm, px in [('SOX 1배', sox['1994-05':]), ('NDX 1배', ndx['1985-10':])]:
    for tgt in (0.05, 0.10):
        for mode in ('A', 'B'):
            v, cyc = run(px, tgt, mode); c, mdd, _ = st(v)
            s = spy.reindex(px.index).ffill().dropna(); sc, sm, _ = st(s)
            cy = pd.DataFrame(cyc, columns=['s', 'e', 'T', 'ret']); d = (cy.e - cy.s).dt.days
            print(f"{nm} 목표+{tgt:.0%} {'보유' if mode=='A' else '쿼터손절'}: CAGR {c*100:.1f}% MDD {mdd*100:.0f}% | S&P {sc*100:.1f}% {sm*100:.0f}% | 사이클 {len(cy)} 최장 {d.max()/365:.1f}년 40회소진 {(cy['T']>=40).mean()*100:.0f}% 현재 {('진행중 '+str(len(v)-1)) if True else ''}")
