"""백테스트 시험: 체결 시점(신호 다음 날 종가), 비용 수기 대조, 비중 표류, 상위 10% 선택, 정답 규약과의 일치."""
import numpy as np
import pandas as pd
import pytest

from dlsol.backtest import backtest_preds, buy_hold, daily_returns, long_short, pick
from dlsol.synth import make_label, make_synth

D = pd.bdate_range("2020-01-06", periods=12).astype("datetime64[ns]")


def panel_from_returns(rets, dates=D, p0=100.0):
    """{종목: [일간 수익률...]} -> 규약 모양 패널(첫날 수익률은 쓰이지 않음)."""
    rows = []
    for t, r in rets.items():
        c = p0 * np.cumprod(1 + np.asarray(r, dtype="float64"))
        for d, x in zip(dates, c):
            rows.append({"date": d, "ticker": t, "open": x, "high": x, "low": x, "close": x, "volume": 1e6})
    return pd.DataFrame(rows)


def preds_of(scores, dates):
    """{종목: 점수} 를 dates 의 모든 날짜에 같은 값으로."""
    return pd.DataFrame([{"date": d, "ticker": t, "pred": s, "window": 0, "seed": 0}
                         for d in dates for t, s in scores.items()])


def test_execution_is_next_day_close():
    """신호 d0. A 가 d1 에 +10%, d2 에 +20%. d1 종가에 사므로 d1 의 +10% 는 못 받고 d2 의 +20% 부터 받는다."""
    ra = [0, .10, .20, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    panel = panel_from_returns({"A": ra, "B": [0] * 12})
    preds = preds_of({"A": 1.0, "B": 0.0}, D[:1])
    r = backtest_preds(preds, panel, frac=0.5, cost=0.0)
    assert r.net.index[0] == D[0] and r.net.index[-1] == D[6]      # 마지막 신호 + 1 + 5일
    assert r.net.loc[D[1]] == pytest.approx(0.0)
    assert r.net.loc[D[2]] == pytest.approx(0.20)
    assert r.turnover.loc[D[1]] == pytest.approx(1.0) and r.turnover.sum() == pytest.approx(1.0)


def test_delay_variant_executes_one_day_later():
    ra = [0, .10, .20, .05, 0, 0, 0, 0, 0, 0, 0, 0]
    panel = panel_from_returns({"A": ra, "B": [0] * 12})
    preds = preds_of({"A": 1.0, "B": 0.0}, D[:1])
    r = backtest_preds(preds, panel, frac=0.5, cost=0.0, delay=2)
    assert r.net.loc[D[2]] == pytest.approx(0.0)
    assert r.net.loc[D[3]] == pytest.approx(0.05)
    assert r.turnover.loc[D[2]] == pytest.approx(1.0)


def test_cost_hand_calc_full_switch():
    """종목 2개, 2일마다 교체, 편도 0.1%. 신호 d0 -> A, d2 -> B.

    d1: 현금에서 A 로 전량 매수. 회전 1, 수익 = -0.001
    d2: A +2%
    d3: A -1% 를 받은 뒤 A 전량 매도 + B 전량 매수. 회전 2, 수익 = 0.99 × (1 - 0.002) - 1
    d4: B -2%      d5: B +1%
    """
    c = 0.001
    panel = panel_from_returns({"A": [0, .01, .02, -.01, .03, 0, 0, 0, 0, 0, 0, 0],
                                "B": [0, 0, .01, .02, -.02, .01, 0, 0, 0, 0, 0, 0]})
    preds = pd.concat([preds_of({"A": 1.0, "B": 0.0}, D[:2]), preds_of({"A": 0.0, "B": 1.0}, D[2:4])])
    r = backtest_preds(preds, panel, hold=2, frac=0.5, cost=c)
    exp = [0.0, -c, 0.02, 0.99 * (1 - 2 * c) - 1, -0.02, 0.01]
    assert list(r.net.index) == list(D[:6])
    np.testing.assert_allclose(r.net.to_numpy(), exp, atol=1e-12)
    np.testing.assert_allclose(r.turnover.to_numpy(), [0, 1, 0, 2, 0, 0], atol=1e-12)
    np.testing.assert_allclose(r.gross.to_numpy(), [0, 0, 0.02, -0.01, -0.02, 0.01], atol=1e-12)


def test_weight_drift_and_partial_rebalance():
    """종목 4개 중 상위 2개(A, B)를 계속 보유. 보유 중 A 만 +10% -> 비중 A 0.5238, B 0.4762.

    다시 반반으로 맞출 때 회전 = |0.5-0.5238| + |0.5-0.4762| = 0.0476, 비용 = 0.001 × 0.0476.
    """
    c = 0.001
    panel = panel_from_returns({"A": [0, 0, .10, 0, 0, 0, 0, 0, 0, 0, 0, 0], "B": [0] * 12,
                                "C": [0] * 12, "E": [0] * 12})
    preds = preds_of({"A": 4.0, "B": 3.0, "C": 2.0, "E": 1.0}, D[:4])
    r = backtest_preds(preds, panel, hold=2, frac=0.5, cost=c)
    wa = 0.5 * 1.10 / 1.05
    turn = abs(0.5 - wa) + abs(0.5 - (1 - wa))
    assert turn == pytest.approx(0.047619, abs=1e-6)
    assert r.net.loc[D[2]] == pytest.approx(0.05)
    assert r.turnover.loc[D[3]] == pytest.approx(turn)
    assert r.net.loc[D[3]] == pytest.approx(-c * turn)


def test_pick_top_decile_counts_and_nan():
    s = pd.Series(np.arange(150.0), index=[f"T{i:03d}" for i in range(150)])
    assert pick(s) == [f"T{i:03d}" for i in range(149, 134, -1)]            # 150종목 -> 15개
    assert len(pick(s.iloc[:30])) == 3 and len(pick(s.iloc[:4])) == 1       # 30 -> 3, 4 -> 최소 1
    assert pick(s, side="bottom")[:2] == ["T000", "T001"]
    s2 = s.copy()
    s2.iloc[-5:] = np.nan                                                   # 점수 없는 종목은 후보에서 빠진다
    top = pick(s2)
    assert "T149" not in top and len(top) == 14 and top[0] == "T144"        # round(0.1 × 145) = 14
    assert len(pick(s2, side="all")) == 145


def test_long_short_and_ew_baseline():
    rets = {f"T{i}": [0] + [0.001 * (i - 4.5)] * 11 for i in range(10)}     # 번호가 클수록 매일 더 오른다
    panel = panel_from_returns(rets)
    preds = preds_of({f"T{i}": float(i) for i in range(10)}, D[:6])
    top = backtest_preds(preds, panel, cost=0.0)
    ls = long_short(preds, panel, cost=0.0)
    ew = backtest_preds(preds, panel, cost=0.0, side="all")
    assert top.net.loc[D[2]] == pytest.approx(0.0045)                       # T9 한 종목
    assert ls.net.loc[D[2]] == pytest.approx(0.009)                         # T9 - T0
    assert ew.net.loc[D[2]] == pytest.approx(0.0, abs=1e-12)
    assert top.n_held.iloc[0] == 1 and ew.n_held.iloc[0] == 10
    ls_c = long_short(preds, panel, cost=0.001)
    assert ls_c.net.loc[D[1]] == pytest.approx(-0.002)                      # 양쪽 다리 진입 비용


def test_backtest_matches_label_contract():
    """신호일 t 에 한 종목을 5일 보유한 복리 수익이 y5[t] = close[t+6]/close[t+1]-1 과 같다."""
    panel, _, label = make_synth(n_tickers=3, start="2010-01-01", end="2010-06-30", seed=3)
    one = panel[panel.ticker == "S001"]
    dates = pd.DatetimeIndex(one["date"])
    preds = pd.DataFrame({"date": dates[:60], "ticker": "S001", "pred": 1.0, "window": 0, "seed": 0})
    r = backtest_preds(preds, one, cost=0.0)
    y = label[label.ticker == "S001"].set_index("date")["y5"]
    for k in range(0, 60, 5):
        hold = r.net.iloc[k + 2:k + 7]
        assert np.prod(1 + hold) - 1 == pytest.approx(y.loc[dates[k]], rel=1e-9)


def test_missing_prices_carry_forward():
    panel = panel_from_returns({"A": [0, .01, .02, .03, 0, 0, 0, 0, 0, 0, 0, 0], "B": [0] * 12})
    panel = panel[~((panel.ticker == "A") & (panel.date == D[2]))]          # A 의 d2 가 빠짐
    c = panel.pivot(index="date", columns="ticker", values="close")
    r = daily_returns(c)
    assert r.loc[D[2], "A"] == 0.0
    assert r.loc[D[3], "A"] == pytest.approx(1.02 * 1.03 - 1)               # 재개일에 한꺼번에


def test_buy_hold():
    c = pd.Series(100 * np.cumprod(1 + np.array([0, .01, .02, .03, -.01])), index=D[:5])
    r = buy_hold(c, D[:5], cost=0.001)
    np.testing.assert_allclose(r.to_numpy(), [0, -0.001, .02, .03, -.01], atol=1e-12)


def test_label_reference_definition():
    panel, _, label = make_synth(n_tickers=5, start="2010-01-01", end="2010-03-31", seed=1)
    c = panel.pivot(index="date", columns="ticker", values="close")
    y = label.pivot(index="date", columns="ticker", values="y5")
    t = 10
    assert y.iloc[t, 2] == pytest.approx(c.iloc[t + 6, 2] / c.iloc[t + 1, 2] - 1)
    assert y.iloc[-6:].isna().all().all() and y.iloc[:-6].notna().all().all()
    rk = label.pivot(index="date", columns="ticker", values="y5_rank").iloc[t]
    assert rk.min() == -0.5 and rk.max() == 0.5 and rk.idxmax() == y.iloc[t].idxmax()
