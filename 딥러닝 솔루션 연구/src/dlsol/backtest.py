"""예측 -> 포트폴리오 백테스트 (설계서 5절).

규칙
- 신호일: 예측이 있는 날짜를 순서대로 세어 hold(5)거래일마다 하나. offset 으로 시작 위치를 바꿀 수 있다.
- 신호일 t 종가 기준 점수 상위 frac(10%)를 동일비중으로. 종목 수 k = max(1, round(frac * 점수 있는 종목 수)).
- 체결: t+delay 일 종가(delay=1 이 기본, 2 는 하루 지연 변형). 체결일 종가에 목표 비중으로 바꾸고,
  그 다음 날부터 수익을 받는다. 그래서 delay=1 이면 신호 t 의 5일 보유 수익은 close[t+6]/close[t+1]-1 = y5[t].
- 체결 사이에는 비중이 가격 따라 흘러간다(매일 재조정하지 않음).
- 비용: 편도 cost × Σ|목표 비중 − 체결 직전 비중|. 사는 쪽과 파는 쪽 모두 센다(전량 교체면 2).
  회전율도 같은 Σ|Δ비중| 이다.
- 가격이 빠진 날: 그 종목의 직전 종가를 이어 쓴다(수익 0, 거래 재개일에 한꺼번에 반영). 상장 전은 0.
- side: "top"(롱 온리), "bottom"(하위 10%, 진단용), "all"(점수 있는 종목 전부 = 동일비중 보유 기준선).

출처: 회계 방식은 3차 연구 `차트 아록리즘 분석/src/ml_backtest.py` 를 참고했다. 그때는 매일 한 묶음씩
교체하는 방식에 비중 표류를 무시했고(12_ML엔진검증.md M2), 여기서는 5일마다 한 번 교체에 표류를 반영한다.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .preds import combine_seeds

HOLD = 5
FRAC = 0.10
COSTS = (0.0005, 0.0010, 0.0020)


@dataclass
class BacktestResult:
    net: pd.Series        # 비용 뺀 일간 수익률
    gross: pd.Series      # 비용 전
    turnover: pd.Series   # 그날의 Σ|Δ비중| (체결일에만 0이 아님)
    n_held: pd.Series     # 체결일마다 보유 종목 수

    def turnover_per_year(self):
        return float(self.turnover.sum() / (len(self.turnover) / 252))


def close_wide(panel):
    c = panel.pivot(index="date", columns="ticker", values="close").sort_index()
    c.index = pd.DatetimeIndex(c.index).astype("datetime64[ns]")
    return c


def daily_returns(close):
    """종가 -> 일간 수익률. 중간 결측은 직전 종가로 잇고, 상장 전은 0."""
    return close.ffill().pct_change(fill_method=None).fillna(0.0)


def pick(scores, frac=FRAC, side="top"):
    """하루치 점수(Series, 종목 색인) -> 고른 종목 목록. 동점은 종목명 순서로 가른다."""
    s = scores.dropna().sort_index()
    if side == "all" or len(s) == 0:
        return list(s.index)
    k = max(1, int(round(frac * len(s))))
    order = s.sort_values(ascending=(side == "bottom"), kind="stable")
    return list(order.index[:k])


def simulate(R, targets, cost):
    """R[T, N] 일간 수익률, targets {날짜 위치: 목표 비중[N]} -> (net, gross, turnover)."""
    T, N = R.shape
    w = np.zeros(N)
    net, gross, turn = np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        g = float(w @ R[t])
        w = w * (1 + R[t]) / (1 + g)          # 비중 표류(현금은 수익 0)
        gross[t] = g
        tw = targets.get(t)
        if tw is None:
            net[t] = g
        else:
            turn[t] = np.abs(tw - w).sum()
            net[t] = (1 + g) * (1 - cost * turn[t]) - 1
            w = tw.copy()
    return net, gross, turn


def backtest_preds(preds, panel, hold=HOLD, frac=FRAC, cost=0.0010, delay=1, offset=0, side="top", close=None,
                   signal_dates=None):
    """예측 파일 -> BacktestResult. 수익률 색인은 첫 신호일부터 마지막 신호의 보유가 끝나는 날까지.

    signal_dates
      None  : 예측이 있는 날짜를 offset 부터 hold 개마다 하나(일별 예측 파일의 기본 동작).
      "all" : 예측 파일의 모든 날짜가 신호일(이미 주 1회만 담긴 파일, 예: Kronos).
      날짜 목록: 그 날짜만 신호일. 예측이 없는 날짜가 섞여 있으면 오류.
    어느 경우든 신호 사이 간격과 무관하게 다음 신호의 체결일까지 보유한다(마지막 신호는 hold 일).
    """
    p = combine_seeds(preds)
    close = close_wide(panel) if close is None else close
    cal = close.index
    score = p.pivot(index="date", columns="ticker", values="pred")
    score.index = pd.DatetimeIndex(score.index).astype("datetime64[ns]")
    pdates = score.index
    assert pdates.isin(cal).all(), "예측 날짜가 패널 달력에 없음"
    if signal_dates is None:
        sig = pdates[offset::hold]
    elif isinstance(signal_dates, str):
        assert signal_dates == "all", signal_dates
        sig = pdates
    else:
        sig = pd.DatetimeIndex(signal_dates).astype("datetime64[ns]").sort_values()
        assert sig.isin(pdates).all(), f"예측이 없는 신호일 {int((~sig.isin(pdates)).sum())}개"
    assert len(sig) > 0, "신호일이 없음"
    start = int(cal.get_loc(sig[0]))
    end = min(len(cal) - 1, int(cal.get_loc(sig[-1])) + delay + hold)
    R = daily_returns(close).to_numpy()[start:end + 1]
    col = {t: i for i, t in enumerate(close.columns)}
    targets, held = {}, {}
    for d in sig:
        e = int(cal.get_loc(d)) + delay - start
        if e >= len(R):
            continue
        names = pick(score.loc[d], frac, side)
        w = np.zeros(R.shape[1])
        if names:
            w[[col[n] for n in names]] = 1.0 / len(names)
        targets[e] = w
        held[cal[start + e]] = len(names)
    net, gross, turn = simulate(R, targets, cost)
    idx = cal[start:end + 1]
    return BacktestResult(pd.Series(net, idx), pd.Series(gross, idx), pd.Series(turn, idx),
                          pd.Series(held, dtype="float64"))


def long_short(preds, panel, cost=0.0010, **kw):
    """상위 10% − 하위 10% (신호 진단용). 비용은 양쪽 다리 회전율에 모두 매긴다."""
    close = kw.pop("close", None)
    close = close_wide(panel) if close is None else close
    top = backtest_preds(preds, panel, cost=0.0, side="top", close=close, **kw)
    bot = backtest_preds(preds, panel, cost=0.0, side="bottom", close=close, **kw)
    turn = top.turnover + bot.turnover
    gross = top.gross - bot.gross
    return BacktestResult(gross - cost * turn, gross, turn, top.n_held)


def buy_hold(close_series, index, cost=0.0010, delay=1):
    """한 종목(SPY) 보유 기준선. index 의 첫날이 신호일, delay 일 뒤 종가에 사서 끝까지 보유."""
    c = close_series.sort_index().ffill()
    r = c.pct_change(fill_method=None).reindex(index).fillna(0.0).to_numpy().copy()
    r[: delay + 1] = 0.0
    if len(r) > delay:
        r[delay] = -cost
    return pd.Series(r, index)
