"""Kronos 실행기의 입력 만들기 시험 (가중치 없이 돈다).

- 절단 불변: t일 이후 행을 지워도 t일의 입력 창이 같다.
- 미래 날짜 표식은 t일과 영업일 규칙만으로 정해진다(실제 미래 달력을 쓰지 않는다).
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from dlsol import kronos_runner as kr  # noqa: E402


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2020-01-01", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = c * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.003, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.003, n)))
    v = rng.uniform(1e6, 2e6, n)
    return pd.DataFrame({"date": d, "open": o, "high": h, "low": l, "close": c, "volume": v})


def test_truncation_invariance():
    df = _toy()
    t_pos = 200
    full = kr.make_window(df.iloc[: t_pos + 1], 128)
    # 미래 행을 망가뜨린 사본에서 t일까지만 잘라도 같아야 한다
    bad = df.copy()
    bad.loc[t_pos + 1:, ["open", "high", "low", "close", "volume"]] *= 7.0
    cut = kr.make_window(bad.iloc[: t_pos + 1], 128)
    for a, b in zip(full, cut):
        np.testing.assert_array_equal(a, b)
    assert full[0].shape == (128, 6) and full[1].shape == (128, 5) and full[2].shape == (kr.HORIZON, 5)
    assert full[0][-1, 3] == np.float32(df["close"].iat[t_pos])      # 창의 마지막 행이 t일


def test_future_stamps_are_business_days_from_t():
    df = _toy()
    w = kr.make_window(df.iloc[:150], 64)
    t = df["date"].iat[149]
    exp = pd.bdate_range(t + pd.Timedelta(days=1), periods=kr.HORIZON)
    np.testing.assert_array_equal(w[2][:, 2], exp.day_of_week.to_numpy())   # weekday 열
    np.testing.assert_array_equal(w[2][:, 3], exp.day.to_numpy())
    assert (w[2][:, :2] == 0).all()                                         # 일봉: 분·시 0


def test_short_or_bad_history_is_skipped():
    df = _toy(50)
    assert kr.make_window(df, 64) is None
    df2 = _toy(100)
    df2.loc[90, "close"] = np.nan
    assert kr.make_window(df2, 64) is None


def test_predict_date_passes_only_rows_up_to_t(monkeypatch):
    """predict_date 가 모델에 넘기는 창이 t일 이후 자료와 무관한지 가짜 모델로 확인."""
    df = _toy()
    seen = {}

    def fake(tok, mdl, max_ctx, xs, x_stamps, y_stamps, **kw):
        seen["xs"] = np.array(xs)
        return np.array(xs)[:, -1:, 3] * (1.0 + 0.01 * np.arange(kr.HORIZON))[None, :] * 2.0   # t+1=2c, t+6=2.1c → pred 0.05

    monkeypatch.setattr(kr, "predict_batch", fake)
    t = df["date"].iat[220]
    a = kr.predict_date(None, None, 512, {"AAA": df}, t, 64, sample_count=1, seed=0)
    xa = seen["xs"].copy()
    bad = df.copy()
    bad.loc[221:, ["open", "high", "low", "close", "volume"]] *= 3.0
    b = kr.predict_date(None, None, 512, {"AAA": bad}, t, 64, sample_count=1, seed=0)
    np.testing.assert_array_equal(xa, seen["xs"])
    assert a["pred"].iat[0] == pytest.approx(0.05, abs=1e-6) and b["pred"].iat[0] == pytest.approx(0.05, abs=1e-6)
    # 그날 거래가 없는 종목은 건너뛴다
    c = kr.predict_date(None, None, 512, {"AAA": df}, pd.Timestamp("2020-01-04"), 64, sample_count=1, seed=0)
    assert len(c) == 0


def test_signal_grid_matches_engine():
    """예측 날짜가 엔진의 재조정 격자(테스트 날짜 전체의 [0::5])와 같다."""
    from dlsol.backtest import HOLD
    from dlsol.splits import make_windows
    cal = pd.bdate_range("2000-01-03", "2026-12-18")
    g = kr.signal_grid(cal)
    test = pd.DatetimeIndex(sorted({d for w in make_windows(cal) for d in w.test_dates}))
    assert kr.STEP == HOLD
    np.testing.assert_array_equal(g, test[0::HOLD])


def test_signal_grid_equals_rebalance_dates_and_is_continuous_at_window_edges():
    """kronos_runner.signal_grid == splits.rebalance_dates, 그리고 창 경계에서도 간격이 늘 5거래일(다시 세지 않음)."""
    from dlsol.splits import make_windows, rebalance_dates
    cal = pd.bdate_range("2000-01-03", "2026-12-18")
    g = kr.signal_grid(cal)
    assert g.equals(rebalance_dates(cal))
    pos = cal.get_indexer(g)
    assert (pos >= 0).all() and (np.diff(pos) == 5).all()
    wins = make_windows(cal)
    assert g[0] == wins[0].test_dates[0] and g[-1] > wins[-1].test_dates[-1] - pd.Timedelta(days=10)
    edges = [w.test_dates[0] for w in wins[1:]]
    assert any(e not in g for e in edges)          # 경계에서 0부터 다시 세면 모든 경계가 격자에 들어감 → 이 경우를 가른다
    clean = g[g >= pd.Timestamp(kr.CLEAN_START)]
    assert clean[0] - pd.Timestamp(kr.CLEAN_START) < pd.Timedelta(days=8)   # 깨끗한 구간 첫 신호일이 7월 첫 주
