import sys; sys.path.insert(0,'종목 모니터링/drawdown-monitor')
p='00_연구총정리.md'; t=open(p,encoding='utf-8',newline='').read(); nl='\r\n' if '\r\n' in t else '\n'
a=next(l for l in t.split(nl) if l.startswith('| 19 |'))
assert t.count(a)==1 and '| 20 |' not in t
t=t.replace(a,a+nl+'| 20 | 12-01 | v3 지속성: 앞으로도 좋을 회사 예측 | `v3 지속성 연구/` | 탈락 | 확인 AUC 0.563 (기준 0.60), 세후 12.3% vs v2 13.4% vs SPY 12.8% |')
h='### 4-1. 종목 고르기'; assert t.count(h)==1
t=t.replace(h,h+nl+nl+'**v3 지속성 연구 (2026-12-01, 탈락)**: 관문 통과 회사 중 5년 뒤에도 좋았던 비율은 학습 34%, 확인 47%. 재투자 수익률·이익률 개선은 약하게 이어졌고(AUC 0.56~0.57) 낮은 부채는 확인 구간에서 뒤집혔다. 과거 재무만으로는 지속성을 쓸 만하게 예측하지 못했다.')
t=t.replace('*마지막 갱신: 2026-11-29*','*마지막 갱신: 2026-12-01*'); open(p,'w',encoding='utf-8',newline='').write(t)
import core
core.send_mail(core.load_config(),'[연구 완료] v3 지속성 연구 — 탈락','<h3>v3 지속성 연구: 탈락</h3><p>좋은 회사가 5년 뒤에도 좋았던 비율: 학습 34%, 확인 47%.<br>예측력(AUC): 학습 0.620 → 확인 0.563 (기준 0.60 미달).<br>세후 수익: v3 12.3% / v2 13.4% / S&amp;P500 12.8%.</p><p>상세: v3 지속성 연구/99_최종보고서.md</p>')
print('summary+mail ok')
