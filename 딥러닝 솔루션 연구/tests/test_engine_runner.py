"""실행기 시험: 심은 신호 회수, 정답 섞기 IC≈0, 모델에 넘어가는 표의 퍼징, 이어 돌리기, 저장 규약."""
import numpy as np
import pandas as pd
import pytest

from dlsol.backtest import backtest_preds
from dlsol.data import DataSource, shuffle_within_date
from dlsol.evaluate import evaluate_preds
from dlsol.metrics import clustered_t, ic_by_date, sharpe
from dlsol.models import make
from dlsol.runner import collect, load_log, run_model
from dlsol.seqstore import SeqStore
from dlsol.splits import make_windows
from dlsol.synth import make_synth, write_synth


@pytest.fixture(scope="module")
def syn():
    return make_synth(n_tickers=40, start="2001-01-01", end="2014-12-31", seed=11, beta=0.004, late_frac=0.2)


@pytest.fixture(scope="module")
def ridge_run(syn, tmp_path_factory):
    panel, feat, label = syn
    out = tmp_path_factory.mktemp("res")
    src = DataSource("syn", "tab", panel=panel, feat=feat, label=label)
    return run_model("ridge", src, make("ridge", src), out_dir=out, log=lambda *_: None), out


def test_planted_signal_is_recovered(syn, ridge_run):
    """합성 데이터에 심은 신호(f_sig)를 엔진이 찾아낸다: 테스트 IC 가 뚜렷이 양수이고 포트폴리오가 기준선을 이긴다."""
    panel, feat, label = syn
    preds, _ = ridge_run
    assert sorted(preds["window"].unique()) == [0, 1, 2] and preds["date"].min().year == 2009
    ic = ic_by_date(preds.merge(label, on=["date", "ticker"]))
    assert ic.mean() > 0.10 and clustered_t(ic) > 5
    top = backtest_preds(preds, panel, cost=0.001)
    ew = backtest_preds(preds, panel, cost=0.001, side="all")
    assert sharpe(top.net) > sharpe(ew.net) + 0.5
    bot = backtest_preds(preds, panel, cost=0.001, side="bottom")
    assert sharpe(bot.net) < sharpe(ew.net)


def test_shuffled_labels_give_zero_ic(syn, tmp_path):
    """같은 날 안에서 정답을 섞어 학습하면 테스트 IC 가 0 근처다(미래 정보가 새지 않는다는 점검)."""
    panel, feat, label = syn
    src = DataSource("syn", "tab", panel=panel, feat=feat, label=label)
    preds = run_model("ridge_shuf", src, make("ridge", src), shuffle_labels=True, out_dir=tmp_path, log=lambda *_: None)
    ic = ic_by_date(preds.merge(label, on=["date", "ticker"]))
    assert abs(ic.mean()) < 0.03 and abs(clustered_t(ic)) < 3


def test_shuffle_within_date_keeps_daily_values():
    _, feat, label = make_synth(n_tickers=10, start="2010-01-01", end="2010-03-31", seed=2)
    df = feat.merge(label, on=["date", "ticker"]).dropna()
    sh = shuffle_within_date(df, seed=1)
    assert (sh[["date", "ticker", "f_sig"]].values == df[["date", "ticker", "f_sig"]].values).all()
    assert not np.allclose(sh["y5"], df["y5"])
    a = df.groupby("date")["y5"].apply(lambda x: sorted(x)).to_dict()
    b = sh.groupby("date")["y5"].apply(lambda x: sorted(x)).to_dict()
    assert a == b                                                   # 날짜별 값 묶음은 그대로, 종목 짝만 바뀜
    assert np.allclose(sh.groupby("ticker")["y5_rank"].count(), df.groupby("ticker")["y5_rank"].count())


class Spy:
    """모델에 실제로 넘어온 표의 날짜를 기록한다."""
    seen = []

    def __init__(self, seed):
        self.info = {}

    def fit(self, train, valid):
        Spy.seen.append({"fit": train["date"], "valid": valid["date"], "fit_y_nan": int(train["y5_rank"].isna().sum())})

    def predict(self, df):
        if len(Spy.seen) and "test" not in Spy.seen[-1]:
            Spy.seen[-1]["test"] = df["date"]
        return np.zeros(len(df))


def test_runner_passes_purged_frames(syn, tmp_path):
    """퍼징 구간(테스트 전 6거래일, 검증 전 6거래일)에 학습 표본이 없다 — 실행기가 모델에 주는 표 기준."""
    panel, feat, label = syn
    src = DataSource("syn", "tab", panel=panel, feat=feat, label=label)
    cal = src.calendar
    Spy.seen = []
    run_model("spy", src, Spy, out_dir=tmp_path, log=lambda *_: None)
    assert len(Spy.seen) == 3
    for s in Spy.seen:
        p_test, p_valid = cal.get_loc(s["test"].min()), cal.get_loc(s["valid"].min())
        assert cal.get_loc(s["valid"].max()) == p_test - 7
        assert cal.get_loc(s["fit"].max()) == p_valid - 7
        assert not s["fit"].isin(cal[p_valid - 6:]).any() and not s["valid"].isin(cal[p_test - 6:]).any()
        assert s["fit_y_nan"] == 0
        assert s["test"].min().year - s["fit"].min().year == 8


def test_date_stride_subsamples_fit_dates(syn, tmp_path):
    panel, feat, label = syn
    src = DataSource("syn", "tab", panel=panel, feat=feat, label=label)
    Spy.seen = []
    w = make_windows(src.calendar)
    run_model("spy3", src, Spy, date_stride=3, out_dir=tmp_path, only_windows=[0], log=lambda *_: None)
    got = pd.DatetimeIndex(np.unique(Spy.seen[0]["fit"]))
    assert got.equals(w[0].fit_dates[::3])
    assert pd.DatetimeIndex(np.unique(Spy.seen[0]["valid"])).equals(w[0].valid_dates)


def test_resume_skips_finished_parts(syn, tmp_path):
    """창 하나만 돌리고 끊긴 뒤 다시 실행하면 끝난 창은 다시 학습하지 않는다. 설정이 다르면 멈춘다."""
    panel, feat, label = syn
    src = DataSource("syn", "tab", panel=panel, feat=feat, label=label)
    Spy.seen = []
    part = run_model("spy", src, Spy, out_dir=tmp_path, only_windows=[0], log=lambda *_: None)
    assert sorted(part["window"].unique()) == [0] and len(Spy.seen) == 1
    full = run_model("spy", src, Spy, out_dir=tmp_path, log=lambda *_: None)
    assert len(Spy.seen) == 3 and sorted(full["window"].unique()) == [0, 1, 2]
    with pytest.raises(RuntimeError):
        run_model("spy", src, Spy, date_stride=2, out_dir=tmp_path, log=lambda *_: None)
    assert not list((tmp_path / "preds" / "_parts" / "spy_syn").glob("*.tmp"))


def test_output_contract(ridge_run):
    """results/preds/<모델>_<유니버스>.parquet: date(datetime64[ns]), ticker, pred, window, seed. (date, ticker, seed) 유일."""
    preds, out = ridge_run
    f = pd.read_parquet(out / "preds" / "ridge_syn.parquet")
    assert list(f.columns) == ["date", "ticker", "pred", "window", "seed"]
    assert pd.api.types.is_datetime64_any_dtype(f["date"]) and str(preds["date"].dtype) == "datetime64[ns]"
    assert not f.duplicated(["date", "ticker", "seed"]).any() and f["pred"].notna().all()
    assert f["date"].is_monotonic_increasing
    lg = load_log("ridge", "syn", out)
    assert len(lg) == 3 and (lg["train_ic"] > 0.1).all() and list(lg["phase"]) == ["dev"] * 3
    assert len(collect("ridge", "syn", out)) == len(f)


def test_multi_seed_rows(syn, tmp_path):
    panel, feat, label = syn
    src = DataSource("syn", "tab", panel=panel, feat=feat, label=label)
    p = run_model("spy", src, Spy, seeds=(0, 1), out_dir=tmp_path, only_windows=[0], log=lambda *_: None)
    assert sorted(p["seed"].unique()) == [0, 1] and (p.groupby("seed").size().nunique() == 1)


def test_file_source_matches_memory_source(tmp_path):
    """규약 경로의 parquet 로 읽어도 같은 표가 나온다(날짜 필터 읽기)."""
    panel, feat, label = write_synth(tmp_path, "syn", n_tickers=8, start="2001-01-01", end="2011-12-30", seed=5)
    mem = DataSource("syn", "tab", panel=panel, feat=feat, label=label)
    fil = DataSource("syn", "tab", data_dir=tmp_path)
    assert fil.calendar.equals(mem.calendar)
    a, b = mem.frame("2005-03-01", "2005-06-30"), fil.frame("2005-03-01", "2005-06-30")
    assert len(a) == len(b) > 0 and list(a.columns) == list(b.columns)
    assert (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all()
    np.testing.assert_allclose(a["f_sig"], b["f_sig"])
    np.testing.assert_allclose(a["y5"], b["y5"])
    seq = DataSource("syn", "seq", data_dir=tmp_path).frame("2005-03-01", "2005-06-30")
    assert list(seq.columns) == ["date", "ticker", "y5", "y5_rank"] and len(seq) == len(a)


def test_evaluate_runs_and_reports(syn, ridge_run):
    panel, feat, label = syn
    preds, out = ridge_run
    spy = panel[panel.ticker == "S000"].set_index("date")["close"]
    summ, yearly = evaluate_preds(preds, label, panel, log=load_log("ridge", "syn", out), spy_close=spy, n_trials=7)
    row = summ.set_index("phase").loc["dev"]
    assert row["IC"] > 0.1 and row["IC_t_cluster"] > 5 and row["overfit_x"] > 0
    assert row["Sharpe_0.05%"] > row["Sharpe_0.10%"] > row["Sharpe_0.20%"]      # 비용이 오르면 내려간다
    assert row["P_sharpe_gt_EW"] > 0.9 and 0 <= row["deflated_sharpe"] <= 1
    assert row["turnover_yr"] > 10 and row["MDD"] < 0 and np.isfinite(row["SPY_Sharpe"])
    assert summ.set_index("phase").loc["confirm", "ic_days"] == 0                # 합성 데이터는 2014년까지
    assert list(yearly.index) == list(range(2009, 2015))


# ---------- 시퀀스 저장소 ----------

def test_seqstore_truncation_invariant(syn):
    """t일 이후 데이터를 지워도 t일의 창이 같다."""
    panel = syn[0]
    cut = pd.Timestamp("2010-06-30")
    full, part = SeqStore(panel), SeqStore(panel[panel.date <= cut])
    q = panel.loc[(panel.date > "2010-06-01") & (panel.date <= cut), ["date", "ticker"]]
    gf, gp = full.locate(q), part.locate(q)
    assert ((gf >= 0) == (gp >= 0)).all() and (gf >= 0).sum() > 500
    np.testing.assert_array_equal(full.gather(gf[gf >= 0]), part.gather(gp[gp >= 0]))


def test_seqstore_channels_and_history(syn):
    panel = syn[0]
    st = SeqStore(panel)
    one = panel[panel.ticker == "S005"].sort_values("date").reset_index(drop=True)
    g = st.locate(one)
    assert (g[:59] == -1).all() and (g[59:] >= 0).all()                         # 60행이 차야 창이 나온다
    assert st.locate(pd.DataFrame({"date": [pd.Timestamp("1990-01-01")], "ticker": ["S005"]}))[0] == -1
    x = st.gather(g[[100]])[0]
    w = one.iloc[41:101]
    assert x.shape == (60, 6) and x.dtype == np.float32
    np.testing.assert_allclose(x[:, 0], np.log(w.close.values / one.close.values[40:100]) / 0.02, atol=1e-4)
    np.testing.assert_allclose(x[:, 1], np.log(w.high.values / w.close.values) / 0.02, atol=1e-4)
    lv = np.log1p(w.volume.values)
    np.testing.assert_allclose(x[:, 4], lv - lv.mean(), atol=1e-4)
    np.testing.assert_allclose(x[:, 5], np.clip(np.log(w.close.values / w.close.values[-1]) / 0.1, -10, 10), atol=1e-4)
    assert x[-1, 5] == 0 and np.abs(x).max() <= 10
    X, idx = st.make_seq(one.iloc[95:105])
    assert X.shape == (10, 60, 6) and list(idx.columns) == ["date", "ticker"]


# ---------- 주 1회 예측 파일(Kronos 형태)과 기간 비교 ----------

def test_rebalance_grid_matches_daily_default_and_continues_across_windows(syn, ridge_run):
    """표준 격자 = 모든 창의 테스트 날짜를 이어 5개마다. 일별 예측의 기본 신호일과 같고, 창 경계에서 다시 세지 않는다."""
    from dlsol.splits import rebalance_dates
    panel = syn[0]
    preds, _ = ridge_run
    cal = pd.DatetimeIndex(np.unique(panel["date"]))
    grid = rebalance_dates(cal)
    pdates = pd.DatetimeIndex(np.unique(preds["date"]))
    assert grid.equals(pdates[::5])
    wins = make_windows(cal)
    test_all = cal[cal >= wins[0].test_dates[0]]
    assert grid.equals(test_all[::5])                                   # B 의 kronos_runner.signal_grid 와 같은 식
    first_w1 = wins[1].test_dates[0]
    assert (len(wins[0].test_dates) % 5 != 0) and first_w1 not in grid  # 경계에서 다시 시작하지 않음을 실제로 가르는 경우


def test_weekly_file_equals_daily_file_on_same_dates(syn, ridge_run):
    """5거래일 간격 날짜만 담은 예측 파일을 '모든 날짜가 신호일' 로 돌리면, 일별 파일의 기본 동작과 수익이 같다."""
    from dlsol.backtest import long_short
    from dlsol.splits import rebalance_dates
    panel, _, label = syn
    preds, _ = ridge_run
    grid = rebalance_dates(np.unique(panel["date"]))
    weekly = preds[preds["date"].isin(grid)]
    assert weekly["date"].nunique() * 5 >= preds["date"].nunique() > weekly["date"].nunique() * 4
    for side in ("top", "all"):
        a = backtest_preds(preds, panel, side=side)
        b = backtest_preds(weekly, panel, side=side, signal_dates="all")
        c = backtest_preds(preds, panel, side=side, signal_dates=grid)
        pd.testing.assert_series_equal(a.net, b.net)
        pd.testing.assert_series_equal(a.net, c.net)
        pd.testing.assert_series_equal(a.turnover, b.turnover)
    pd.testing.assert_series_equal(long_short(preds, panel).net, long_short(weekly, panel, signal_dates="all").net)
    wrong = backtest_preds(weekly, panel)                               # 기본 동작에 주 1회 파일을 넣으면 25일마다만 매매(막아야 할 사용법)
    assert (wrong.turnover > 0).sum() * 4 < (a.turnover > 0).sum()
    with pytest.raises(AssertionError):
        backtest_preds(weekly, panel, signal_dates=preds["date"].unique()[:7])   # 예측 없는 신호일은 오류
    # IC: 주 1회 파일의 날짜별 IC 는 일별 파일의 같은 날짜 IC 와 같다
    ic_d = ic_by_date(preds.merge(label, on=["date", "ticker"]))
    ic_w = ic_by_date(weekly.merge(label, on=["date", "ticker"]))
    pd.testing.assert_series_equal(ic_w, ic_d[ic_d.index.isin(grid)])


def test_compare_period_uses_common_signal_dates(syn, ridge_run):
    from dlsol.evaluate import compare_period, evaluate_period
    from dlsol.splits import rebalance_dates
    panel, _, label = syn
    preds, _ = ridge_run
    grid = rebalance_dates(np.unique(panel["date"]))
    weekly = preds[preds["date"].isin(grid) & (preds["date"] >= "2012-07-01")]   # 주 1회, 늦게 시작하는 모델
    noise = preds.assign(pred=np.random.default_rng(0).standard_normal(len(preds)))
    t = compare_period({"ridge": preds, "weekly": weekly, "noise": noise}, label, panel, "2012-07-01").set_index("model")
    assert t["signal_days"].nunique() == 1 and t.loc["ridge", "signal_days"] == weekly["date"].nunique()
    for c in ("IC", "Sharpe", "CAGR", "EW_Sharpe", "IC_t_simple", "IC_lo5", "IC_hi95"):
        assert t.loc["ridge", c] == pytest.approx(t.loc["weekly", c])            # 같은 예측·같은 신호일이면 같은 숫자
    assert t["EW_Sharpe"].nunique() == 1                                        # 기준선도 같은 신호일
    assert t.loc["ridge", "IC_lo5"] > 0 > t.loc["noise", "IC_lo5"] and t.loc["ridge", "IC_t_simple"] > 5
    assert t.loc["ridge", "IC_lo5"] < t.loc["ridge", "IC"] < t.loc["ridge", "IC_hi95"]
    one = evaluate_period(preds, label, panel, "2012-07-01", "2013-06-28", grid, name="r")
    assert one["start"] == "2012-07-01" and 45 <= one["signal_days"] <= 52 and one["signal_days_without_pred"] == 0


# ---------- 인계 후 추가(C, 2026-12-20): 비용 없는 기준선, 종목 수 표시, compare 명령 ----------

def test_nocost_baseline_and_ticker_counts(syn, ridge_run):
    """비용 없는 동일비중 기준선(참고 열)과 종목 수·보유 수 표시. U2 크기(31종목)면 상위 10% = 3종목."""
    from dlsol.evaluate import evaluate_period
    from dlsol.splits import rebalance_dates
    panel, _, label = syn
    preds, _ = ridge_run
    row = evaluate_preds(preds, label, panel)[0].set_index("phase").loc["dev"]
    assert row["EW_nocost_Sharpe"] > row["EW_Sharpe"] and row["EW_nocost_CAGR"] > row["EW_CAGR"]
    assert row["P_sharpe_gt_EW_nocost"] <= row["P_sharpe_gt_EW"]
    n = preds.groupby("date")["ticker"].size()
    assert row["n_tickers_median"] == n.median() and row["n_held_median"] == max(1, round(0.1 * n.median()))
    # U2 크기: 31종목만 남긴 예측
    keep = sorted(panel["ticker"].unique())[:31]
    p31 = preds[preds["ticker"].isin(keep)]
    grid = rebalance_dates(np.unique(panel["date"]))
    r = evaluate_period(p31, label, panel, "2013-01-01", signal_dates=grid, name="u2size")
    n31 = p31[p31["date"].isin(grid) & (p31["date"] >= "2013-01-01")].groupby("date")["ticker"].size()
    assert r["n_tickers_median"] == n31.median() <= 31 and r["n_held_median"] == max(1, round(0.1 * n31.median()))
    sig = grid[(grid >= "2013-01-01") & grid.isin(p31["date"])]
    ew0 = backtest_preds(p31, panel, cost=0.0, side="all", signal_dates=sig)
    assert r["EW_nocost_Sharpe"] == pytest.approx(sharpe(ew0.net)) and r["EW_nocost_Sharpe"] > r["EW_Sharpe"]


def test_compare_kronos_like_file_and_cli(syn, ridge_run, tmp_path, monkeypatch):
    """Kronos 형태 파일(주 1회, window=-1, 보조 열 clean)과 일별 모델을 compare 명령으로 같은 신호일에 비교."""
    import dlsol.__main__ as cli
    import dlsol.runner as runner
    from dlsol.splits import rebalance_dates
    panel, feat, label = syn
    preds, _ = ridge_run
    start = "2012-07-01"
    grid = rebalance_dates(np.unique(panel["date"]))
    kr = preds[preds["date"].isin(grid) & (preds["date"] >= start)].assign(window=-1, clean=True)
    files = {"kronos": kr, "ridge": preds}
    monkeypatch.setattr(runner, "load_preds", lambda m, u, out_dir=None: files[m])
    monkeypatch.setattr(cli, "DataSource", lambda u, k: DataSource("syn", "seq", panel=panel, feat=feat, label=label))
    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    cli.main(["compare", "--models", "kronos,ridge", "--universe", "syn", "--start", start])
    t = pd.read_csv(tmp_path / "eval" / f"compare_syn_{start}.csv").set_index("model")
    assert list(t.index) == ["kronos", "ridge"] and t["signal_days"].nunique() == 1
    assert t.loc["kronos", "signal_days"] == kr["date"].nunique() and (t["signal_days_without_pred"] == 0).all()
    for c in ("IC", "IC_t_simple", "IC_lo5", "IC_hi95", "Sharpe", "EW_Sharpe", "EW_nocost_Sharpe", "n_tickers_median"):
        assert t.loc["kronos", c] == pytest.approx(t.loc["ridge", c])


def test_predict_input_has_no_label_columns(syn, tmp_path):
    """사후 구조 보완(2026-12-20): runner 가 predict 에 넘기는 표(테스트·학습 IC 용)에 y5·y5_rank 가 없다. fit 에는 있다."""
    panel, feat, label = syn
    seen = {"fit": [], "predict": []}

    class Probe:
        def fit(self, train, valid):
            seen["fit"].append(set(train.columns) | set(valid.columns))

        def predict(self, df):
            seen["predict"].append(set(df.columns))
            return df["f_sig"].to_numpy("float64")

    src = DataSource("syn", "tab", panel=panel, feat=feat, label=label)
    run_model("probe", src, lambda s: Probe(), out_dir=tmp_path, log=lambda *_: None)
    assert seen["predict"] and all(not ({"y5", "y5_rank"} & c) for c in seen["predict"])
    assert all("f_sig" in c for c in seen["predict"]) and all({"y5", "y5_rank"} <= c for c in seen["fit"])


def test_predict_today_cli(syn, tmp_path, monkeypatch, capsys):
    """dlsol predict: 최근 8년 창(테스트 없음)으로 학습해 패널 마지막 날 순위를 낸다. 첫 줄은 연구 판정 경고."""
    import contextlib
    import dlsol.__main__ as cli
    from dlsol.runner import latest_window
    panel, feat, label = syn
    monkeypatch.setattr(cli, "DataSource", lambda u, k: DataSource("syn", k, panel=panel, feat=feat, label=label))
    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    monkeypatch.setattr(cli, "run_lock", lambda *a, **k: contextlib.nullcontext())
    cli.main(["predict", "--model", "ridge", "--universe", "syn", "--top", "5"])
    assert capsys.readouterr().out.splitlines()[0] == cli.VERDICT_WARNING
    out = pd.read_csv(tmp_path / "today_ridge_syn.csv")
    last = panel["date"].max()
    n_last = panel.loc[panel.date == last, "ticker"].nunique()
    assert (pd.to_datetime(out["date"]) == last).all() and len(out) == n_last
    assert out["rank"].tolist() == list(range(1, n_last + 1)) and out["pred"].is_monotonic_decreasing
    sig = feat[feat.date == last].set_index("ticker")["f_sig"]
    assert np.corrcoef(out.set_index("ticker")["pred"], sig.reindex(out["ticker"]))[0, 1] > 0.5   # 심은 신호를 따른다
    cal = pd.DatetimeIndex(np.unique(panel["date"]))
    w = latest_window(cal)
    assert w.test_dates[0] == last and w.fit_dates[0] > last - pd.DateOffset(years=8)
    assert cal.get_loc(w.valid_dates[-1]) + 6 < cal.get_loc(last) and len(w.valid_dates) == 252
