"""지표 시험: IC, 연도 군집 t, 성과 지표 수기 대조, 부트스트랩, deflated Sharpe."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from dlsol.metrics import (bootstrap_sharpe_prob, clustered_t, deflated_sharpe, ic_by_date, nonoverlap_t,
                           overfit_ratio, perf_stats, sharpe, yearly_ic)
from dlsol.preds import combine_seeds, ensemble


def test_ic_matches_scipy_spearman():
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.bdate_range("2020-01-01", periods=30):
        y = rng.standard_normal(40)
        p = 0.5 * y + rng.standard_normal(40)
        rows += [{"date": d, "pred": a, "y5": b} for a, b in zip(p, y)]
    df = pd.DataFrame(rows)
    ic = ic_by_date(df)
    for d, g in df.groupby("date"):
        assert ic.loc[d] == pytest.approx(st.spearmanr(g.pred, g.y5)[0], abs=1e-12)


def test_ic_perfect_inverse_and_small_days():
    d = pd.Timestamp("2020-01-02")
    df = pd.DataFrame({"date": d, "pred": np.arange(10.0), "y5": np.arange(10.0) ** 3})
    assert ic_by_date(df).iloc[0] == pytest.approx(1.0)
    assert ic_by_date(df.assign(pred=-df.pred)).iloc[0] == pytest.approx(-1.0)
    assert len(ic_by_date(df.iloc[:4])) == 0                       # 5종목 미만인 날은 뺀다
    assert len(ic_by_date(df.assign(pred=1.0))) == 0               # 예측이 상수인 날도 뺀다
    df.loc[0, "y5"] = np.nan                                       # 정답 없는 행은 빼고 계산
    assert ic_by_date(df).iloc[0] == pytest.approx(1.0)


def test_clustered_t_hand_calc():
    """2년, 해마다 2일. IC = [0.1, 0.3 | 0.2, 0.0], 평균 0.15.

    잔차 [-0.05, 0.15 | 0.05, -0.15] -> 연도 합 [0.10, -0.10] -> Var = 2/1 × (0.01+0.01)/16 = 0.0025, t = 3.0
    """
    ic = pd.Series([0.1, 0.3, 0.2, 0.0], index=pd.DatetimeIndex(["2019-03-01", "2019-06-03", "2020-03-02", "2020-06-01"]))
    assert clustered_t(ic) == pytest.approx(3.0)


def test_clustered_t_is_more_conservative_when_years_differ():
    """해 안에서는 비슷하고 해끼리 다른 IC 는, 날짜를 독립으로 본 t 보다 군집 t 가 훨씬 작아야 한다."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2011-01-03", "2018-12-31")
    year_eff = dict(zip(range(2011, 2019), rng.normal(0.02, 0.03, 8)))
    ic = pd.Series([year_eff[y] for y in idx.year] + rng.normal(0, 0.05, len(idx)), index=idx)
    naive = ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))
    assert abs(clustered_t(ic)) < abs(naive) / 3
    assert np.isnan(clustered_t(ic[ic.index.year == 2011]))        # 군집이 하나면 정의 안 됨
    assert yearly_ic(ic).loc[2013] == pytest.approx(ic[ic.index.year == 2013].mean())
    assert np.isfinite(nonoverlap_t(ic))


def test_perf_stats_hand_calc():
    r = np.array([0.10, -0.50, 0.20, 0.05])
    s = perf_stats(r)
    eq = 1.1 * 0.5 * 1.2 * 1.05
    assert s["CAGR"] == pytest.approx(eq ** (252 / 4) - 1)
    assert s["MDD"] == pytest.approx(-0.5)                         # 1.10 -> 0.55
    assert s["vol"] == pytest.approx(np.std(r, ddof=1) * np.sqrt(252))
    assert s["Sharpe"] == pytest.approx(r.mean() / np.std(r, ddof=1) * np.sqrt(252))
    assert perf_stats(np.array([-0.1, 0.05]))["MDD"] == pytest.approx(-0.1)   # 첫날 손실도 낙폭
    assert overfit_ratio(0.06, 0.02) == pytest.approx(3.0) and np.isnan(overfit_ratio(0.06, -0.01))


def test_bootstrap_sharpe_prob():
    rng = np.random.default_rng(2)
    base = pd.Series(rng.normal(0.0003, 0.01, 2000))
    assert bootstrap_sharpe_prob(base + 0.001, base)["prob"] > 0.99          # 매일 0.1%p 더 벌면 거의 확실
    assert bootstrap_sharpe_prob(base - 0.001, base)["prob"] < 0.01
    # 참 Sharpe 가 같은 독립 수익률 40쌍: 우위 확률이 한쪽으로 쏠리지 않고 0~1 에 고르게 퍼져야 한다(보정 확인)
    ps = []
    for s in range(40):
        g = np.random.default_rng(100 + s)
        ps.append(bootstrap_sharpe_prob(pd.Series(g.normal(0.0003, 0.01, 2000)),
                                        pd.Series(g.normal(0.0003, 0.01, 2000)), n_boot=500)["prob"])
    ps = np.array(ps)
    assert 0.35 < ps.mean() < 0.65 and (ps >= 0.9).mean() <= 0.25 and (ps <= 0.1).mean() <= 0.25
    other = pd.Series(rng.normal(0.0003, 0.01, 2000))
    a =bootstrap_sharpe_prob(other, base, seed=5)
    assert a == bootstrap_sharpe_prob(other, base, seed=5)                    # 씨앗이 같으면 같은 답
    assert a["diff"] == pytest.approx(sharpe(other) - sharpe(base))


def test_deflated_sharpe():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0006, 0.01, 2000)
    d1, d10, d100 = (deflated_sharpe(r, n) for n in (1, 10, 100))
    assert d1 > d10 > d100                                         # 시도가 많을수록 깎인다
    # 시도 1번이면 SR0 = 0: 정규 수익률에서는 대략 Φ(SR × sqrt(T-1))
    sr = r.mean() / r.std(ddof=1)
    assert d1 == pytest.approx(st.norm.cdf(sr * np.sqrt(1999)), abs=0.01)
    # SR0 수기 대조: N=10, V=1/(T-1)
    g = 0.5772156649015329
    sr0 = np.sqrt(1 / 1999) * ((1 - g) * st.norm.ppf(0.9) + g * st.norm.ppf(1 - 1 / (10 * np.e)))
    den = np.sqrt(1 - st.skew(r) * sr + (st.kurtosis(r, fisher=False) - 1) / 4 * sr ** 2)
    assert d10 == pytest.approx(st.norm.cdf((sr - sr0) * np.sqrt(1999) / den), abs=1e-12)
    assert deflated_sharpe(r, 10, trial_sharpes=[0.1, 0.9, 1.5, -0.5]) < d10  # 시도들 Sharpe 가 넓게 퍼지면 더 깎인다


def test_combine_seeds_and_ensemble():
    d = pd.Timestamp("2020-01-02")
    t = list("ABCDE")
    s0 = pd.DataFrame({"date": d, "ticker": t, "pred": [1, 2, 3, 4, 5.0], "window": 0, "seed": 0})
    s1 = pd.DataFrame({"date": d, "ticker": t, "pred": [50, 40, 30, 20, 10.0], "window": 0, "seed": 1})
    c = combine_seeds(pd.concat([s0, s1]))
    assert list(c.columns) == ["date", "ticker", "pred", "window"]
    np.testing.assert_allclose(c.pred, 0.6)                        # 정반대 순위 두 개의 평균은 모두 같다
    assert list(combine_seeds(s0).pred) == [1, 2, 3, 4, 5.0]       # 씨앗 하나면 그대로
    e = ensemble([s0, s0, s1.iloc[:4]])                            # 세 번째 모델에 E 가 없으면 E 는 빠진다
    assert list(e.ticker) == list("ABCD") and list(e.columns) == ["date", "ticker", "pred", "window", "seed"]
    assert e.pred.is_monotonic_increasing                          # 2:1 로 오름차순 쪽이 이긴다
