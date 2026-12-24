"""연구 22 구성별 평가(evaluate_config) 시험: 합성 자료에서 엔진과 따로 짠 구현으로 대조한다.

독립 구현
- 장부: 현금·보유 주식 수로 매일 평가액을 다시 계산한다(비중 표류 공식을 쓰지 않음).
  체결일 종가에 수수료 = 편도 비용 × Σ|목표 금액 − 현재 금액|, 남은 돈으로 목표 비중만큼 주식을 산다.
- 씨앗 평균: 씨앗·날짜별 순위(numpy argsort)의 평균.
- IC: scipy spearmanr, 연도 군집 t 는 공식을 여기서 다시 쓴다.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from dlsol.evaluate import CONFIGS22, GROUPS22, N_TRIALS22, evaluate_config
from dlsol.backtest import backtest_preds
from dlsol.metrics import bootstrap_sharpe_prob, deflated_sharpe

TICKERS = [t for v in GROUPS22.values() for t in v]          # 37개
DATES = pd.bdate_range("2017-01-02", "2020-06-30").astype("datetime64[ns]")
LATE = {"EWI": 120, "XME": 300, "IWO": 450}                  # 중간 상장(앞부분 행 없음). 종목 수 34·35·36·37 → 0.3n 이 x.5 인 35 를 거친다
HOLE = ("SMH", 200)                                          # 하루 가격·예측 없음(직전 종가 이어 쓰기)


def make_data(seed=0, n_seeds=3):
    rng = np.random.default_rng(seed)
    T, N = len(DATES), len(TICKERS)
    r = 0.0003 + 0.01 * rng.standard_normal((T, 1)) + 0.015 * rng.standard_normal((T, N))
    close = 100 * np.cumprod(1 + r, axis=0)
    alive = np.ones((T, N), dtype=bool)
    for t, k in LATE.items():
        alive[:k, TICKERS.index(t)] = False
    alive[HOLE[1], TICKERS.index(HOLE[0])] = False
    c = pd.DataFrame(np.where(alive, close, np.nan), index=DATES, columns=TICKERS)
    y5 = c.ffill().shift(-6) / c.ffill().shift(-1) - 1          # 규약: close[t+6]/close[t+1]-1
    y5 = y5.where(alive)
    panel = c.stack().rename("close").reset_index().rename(columns={"level_0": "date", "level_1": "ticker"})
    label = y5.stack().rename("y5").reset_index().rename(columns={"level_0": "date", "level_1": "ticker"})
    preds = []
    for s in range(n_seeds):
        p = (y5.fillna(0) + 0.03 * rng.standard_normal((T, N))).where(alive)
        x = p.stack().rename("pred").reset_index().rename(columns={"level_0": "date", "level_1": "ticker"})
        preds.append(x.assign(window=0, seed=s))
    return c, y5, panel, label, pd.concat(preds, ignore_index=True)


def seed_avg(preds):
    """씨앗·날짜별 순위 백분위의 평균 -> 날짜 × 종목 표."""
    out = []
    for s, g in preds.groupby("seed"):
        w = g.pivot(index="date", columns="ticker", values="pred")
        a = w.to_numpy()
        rk = np.full(a.shape, np.nan)
        for i in range(len(a)):
            ok = np.isfinite(a[i])
            o = np.argsort(np.argsort(a[i][ok]))
            rk[i, ok] = (o + 1) / ok.sum()
        out.append(rk)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # 상장 전 칸은 모든 씨앗이 NaN
        m = np.nanmean(out, axis=0)
    return pd.DataFrame(m, index=w.index, columns=w.columns)[TICKERS].round(12)   # 동점을 정확히


def ledger(c, score, frac, hold, cost, delay=1, side="top"):
    """장부 방식 백테스트 -> (일간 수익률 Series, 체결일 목록, 체결일별 보유 종목, 체결일별 회전율)."""
    px = c.ffill()
    sig = list(score.index[::hold])
    cal = list(c.index)
    s0 = cal.index(sig[0])
    end = min(len(cal) - 1, cal.index(sig[-1]) + delay + hold)
    execs = {}
    for d in sig:
        e = cal.index(d) + delay
        if e > end:
            continue
        sc = score.loc[d].dropna()
        if side == "all":
            names = sorted(sc.index)
        else:
            k = max(1, int(round(frac * len(sc))))
            names = sorted(sc.index, key=lambda t: (-sc[t], t))[:k]   # 동점은 종목명 순
        execs[cal[e]] = names
    cash, sh = 1.0, pd.Series(0.0, index=c.columns)
    prev, out, turn = 1.0, [], {}
    for t in range(s0, end + 1):
        d = cal[t]
        p = px.iloc[t].fillna(0.0)
        v = cash + float((sh * p).sum())
        if d in execs:
            names = execs[d]
            tgt = pd.Series(0.0, index=c.columns)
            tgt[names] = v / len(names)
            turn[d] = float((tgt - sh * p).abs().sum()) / v
            fee = cost * turn[d] * v
            v -= fee
            sh = pd.Series(0.0, index=c.columns)
            sh[names] = (v / len(names)) / p[names]
            cash = 0.0
        out.append(v / prev - 1)
        prev = v
    return pd.Series(out, index=cal[s0:end + 1]), list(execs), execs, turn


def spy_ledger(spy, index, cost, delay=1):
    """신호 첫날부터: delay 일 뒤 종가에 수수료를 내고 전액 매수, 끝까지 보유."""
    px = spy.reindex(index).ffill()
    v, prev, out = 1.0, 1.0, []
    for i, d in enumerate(index):
        if i == delay:
            v = 1.0 - cost
            n = v / px.iloc[i]
        elif i > delay:
            v = n * px.iloc[i]
        out.append(v / prev - 1)
        prev = v
    return pd.Series(out, index=index)


def phase(s, ph):
    y = pd.DatetimeIndex(s.index).year
    return s if ph == "all" else s[y <= 2018] if ph == "dev" else s[y > 2018]


def ann_sharpe(r):
    return r.mean() / r.std(ddof=1) * np.sqrt(252)


def my_ic(score, y5, groups=None):
    ics = {}
    for d in score.index:
        a, b = score.loc[d], y5.loc[d]
        ok = a.notna() & b.notna()
        if groups is not None:
            ok &= a.index.isin(groups)
        if ok.sum() >= 5:
            ics[d] = st.spearmanr(a[ok].to_numpy(), b[ok].reindex(a[ok].index).to_numpy())[0]
    return pd.Series(ics)


def my_cluster_t(ic):
    y = ic.index.year
    e = ic - ic.mean()
    s = e.groupby(y).sum()
    G, n = len(s), len(ic)
    return ic.mean() / np.sqrt(G / (G - 1) * (s ** 2).sum() / n ** 2)


@pytest.fixture(scope="module")
def data():
    c, y5, panel, label, preds = make_data()
    spy = pd.Series(100 * np.cumprod(1 + 0.0004 + 0.011 * np.random.default_rng(9).standard_normal(len(DATES))),
                    index=DATES)
    summ, yearly, grp = evaluate_config(preds, label, panel, spy_close=spy)
    return dict(c=c, y5=y5, panel=panel, label=label, preds=preds, spy=spy, score=seed_avg(preds),
                summ=summ, yearly=yearly, grp=grp)


def test_configs_registered():
    assert CONFIGS22 == {"T30-5": {"frac": 0.3, "hold": 5}, "T30-20": {"frac": 0.3, "hold": 20}}
    assert N_TRIALS22 == 12
    assert [len(v) for v in GROUPS22.values()] == [13, 12, 6, 6] and len(set(TICKERS)) == 37


@pytest.mark.parametrize("cfg", list(CONFIGS22))
@pytest.mark.parametrize("cost", [0.0005, 0.0010, 0.0020])
def test_engine_matches_ledger(data, cfg, cost):
    f, h = CONFIGS22[cfg]["frac"], CONFIGS22[cfg]["hold"]
    mine, _, _, _ = ledger(data["c"], data["score"], f, h, cost)
    r = backtest_preds(data["preds"], data["panel"], frac=f, hold=h, cost=cost)
    assert list(r.net.index) == list(mine.index)
    np.testing.assert_allclose(r.net.to_numpy(), mine.to_numpy(), atol=1e-12)


def test_hold20_periods_and_cost_by_ledger(data):
    """hold 20: 체결일 간격이 정확히 20거래일, 마지막 보유는 20일(자료 끝이면 거기까지), 체결일에만 비용."""
    c, score = data["c"], data["score"]
    r0, execs, picks, _ = ledger(c, score, 0.3, 20, 0.0)
    r1, _, _, _ = ledger(c, score, 0.3, 20, 0.001)
    cal = list(c.index)
    pos = [cal.index(d) for d in execs]
    assert set(np.diff(pos)) == {20}
    assert cal.index(r0.index[-1]) - pos[-1] == min(20, len(cal) - 1 - pos[-1])   # 자료 끝에서는 잘림
    assert pos[0] == cal.index(score.index[0]) + 1                     # 신호 다음 날 체결
    diff = (r0 - r1).abs()
    assert set(diff[diff > 1e-15].index) <= set(execs)                 # 비용은 체결일에만
    # 첫 체결: 현금 -> 전량 매수, 회전 1 → 수익 = -0.001
    assert r1.loc[execs[0]] == pytest.approx(-0.001)
    # 종목 수: 0.3n 반올림(파이썬 round, n=35 면 10)
    for d, names in picks.items():
        n = int(score.loc[cal[cal.index(d) - 1]].notna().sum())
        assert len(names) == max(1, int(round(0.3 * n)))
    e = backtest_preds(data["preds"], data["panel"], frac=0.3, hold=20, cost=0.001)
    assert list(e.turnover[e.turnover > 0].index) == execs
    assert list(e.n_held.to_numpy()) == [len(picks[d]) for d in execs]


@pytest.mark.parametrize("cfg", list(CONFIGS22))
@pytest.mark.parametrize("ph", ["all", "dev", "confirm"])
def test_summary_matches_independent(data, cfg, ph):
    f, h = CONFIGS22[cfg]["frac"], CONFIGS22[cfg]["hold"]
    row = data["summ"].set_index(["config", "phase"]).loc[(cfg, ph)]
    c, score = data["c"], data["score"]
    for cost in (0.0005, 0.0010, 0.0020):
        r, _, _, _ = ledger(c, score, f, h, cost)
        assert row[f"Sharpe_{cost * 100:.2f}%"] == pytest.approx(ann_sharpe(phase(r, ph)), rel=1e-9)
    net, _, _, turn = ledger(c, score, f, h, 0.001)
    n = phase(net, ph)
    eq = (1 + n).cumprod()
    assert row["MDD"] == pytest.approx((eq / np.maximum.accumulate(np.maximum(eq, 1.0)) - 1).min(), rel=1e-9)
    assert row["CAGR_0.10%"] == pytest.approx(eq.iloc[-1] ** (252 / len(n)) - 1, rel=1e-9)
    # 회전율: 체결일마다 Σ|목표 금액 − 보유 금액| ÷ 평가액 (장부에서 셈)
    t = phase(pd.Series(turn), ph)
    assert row["turnover_yr"] == pytest.approx(t.sum() / len(n) * 252, rel=1e-9)
    assert row["rebalances"] == len(t)
    d2, _, _, _ = ledger(c, score, f, h, 0.001, delay=2)
    assert row["Sharpe_delay2"] == pytest.approx(ann_sharpe(phase(d2, ph)), rel=1e-9)
    ew, _, _, _ = ledger(c, score, f, h, 0.001, side="all")
    assert row["EW_Sharpe"] == pytest.approx(ann_sharpe(phase(ew, ph)), rel=1e-9)
    assert row["P_sharpe_gt_EW"] == pytest.approx(bootstrap_sharpe_prob(n, phase(ew, ph))["prob"])
    spy = spy_ledger(data["spy"], ew.index, 0.001)
    assert row["SPY_Sharpe"] == pytest.approx(ann_sharpe(phase(spy, ph)), rel=1e-9)
    assert row["deflated_sharpe"] == pytest.approx(deflated_sharpe(n, 12), rel=1e-9)
    # IC(구성과 무관)
    ic = phase(my_ic(score, data["y5"]), ph)
    assert row["ic_days"] == len(ic)
    assert row["IC"] == pytest.approx(ic.mean(), rel=1e-9)
    assert row["IC_t_cluster"] == pytest.approx(my_cluster_t(ic), rel=1e-9)
    x = ic.to_numpy()[::5]
    assert row["IC_t_nonoverlap"] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(len(x)), rel=1e-9)


def test_yearly_and_group_ic(data):
    ic = my_ic(data["score"], data["y5"])
    yr = ic.groupby(ic.index.year).mean()
    np.testing.assert_allclose(data["yearly"]["IC"].to_numpy(), yr.to_numpy(), rtol=1e-9)
    g = data["grp"].set_index(["group", "phase"])
    assert set(g.index.get_level_values(0)) == set(GROUPS22)
    for k, names in GROUPS22.items():
        gi = my_ic(data["score"], data["y5"], names)
        for ph in ("all", "dev", "confirm"):
            x = phase(gi, ph)
            assert g.loc[(k, ph), "ic_days"] == len(x)
            assert g.loc[(k, ph), "IC"] == pytest.approx(x.mean(), rel=1e-9)
            assert g.loc[(k, ph), "IC_t_cluster"] == pytest.approx(my_cluster_t(x), rel=1e-9)
    # 규모스타일 6종목: IWO 상장(450일째) 전에는 5종목이어도 날짜가 남는다(min_n=5)
    assert g.loc[("규모스타일", "all"), "ic_days"] == g.loc[("국가", "all"), "ic_days"]


def test_seed_average_used(data):
    """씨앗 하나만 쓰면 결과가 달라야 한다(= 씨앗 평균을 실제로 거침)."""
    one = data["preds"][data["preds"]["seed"] == 0]
    s1, _, _ = evaluate_config(one, data["label"], data["panel"], configs={"T30-5": CONFIGS22["T30-5"]}, groups=None)
    a = data["summ"].query("config == 'T30-5' and phase == 'all'")["IC"].iloc[0]
    assert s1.query("phase == 'all'")["IC"].iloc[0] != pytest.approx(a)
