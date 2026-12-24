"""예측 파일 하나를 설계서 6절의 판정 재료로 바꾼다: 구간(전체/개발/확인)별 요약 행과 연도별 IC.

판정(채택/보류/탈락) 자체는 매니저가 한다. 여기서는 숫자만 낸다.
"""
import numpy as np
import pandas as pd

from .backtest import COSTS, backtest_preds, buy_hold, close_wide, long_short
from .metrics import (bootstrap_sharpe_prob, clustered_t, deflated_sharpe, ic_by_date, nonoverlap_t,
                      overfit_ratio, perf_stats, sharpe, yearly_ic)
from .preds import combine_seeds
from .splits import DEV_LAST_YEAR

PHASES = ("all", "dev", "confirm")


def _phase(s, phase):
    if phase == "all":
        return s
    y = pd.DatetimeIndex(s.index).year
    return s[y <= DEV_LAST_YEAR] if phase == "dev" else s[y > DEV_LAST_YEAR]


def evaluate_preds(preds, label, panel, log=None, spy_close=None, n_trials=1, base_cost=0.0010):
    """-> (summary DataFrame: 구간별 한 행, yearly DataFrame: 연도별 IC).

    log: runner 의 기록(창·씨앗별 train_ic). spy_close: SPY 종가 Series(날짜 색인).
    n_trials: 이 연구에서 시도한 모델·설정 수(deflated Sharpe 용).
    """
    p = combine_seeds(preds)
    lab = label[["date", "ticker", "y5"]].copy()
    lab["date"] = pd.to_datetime(lab["date"]).astype("datetime64[ns]")
    j = p.merge(lab, on=["date", "ticker"], how="left")
    ic = ic_by_date(j)
    seed_ic = {}
    if "seed" in preds and preds["seed"].nunique() > 1:
        for s, g in preds.groupby("seed"):
            seed_ic[int(s)] = ic_by_date(g.merge(lab, on=["date", "ticker"], how="left"))
    close = close_wide(panel)
    bt = {c: backtest_preds(p.assign(seed=0), panel, cost=c, close=close) for c in COSTS}
    delayed = backtest_preds(p.assign(seed=0), panel, cost=base_cost, delay=2, close=close)
    ls = long_short(p.assign(seed=0), panel, cost=base_cost, close=close)
    ew = backtest_preds(p.assign(seed=0), panel, cost=base_cost, side="all", close=close)
    ew0 = backtest_preds(p.assign(seed=0), panel, cost=0.0, side="all", close=close)   # 참고: 비용을 물리지 않은 기준선
    n_names = p.groupby("date")["ticker"].size()
    spy = buy_hold(spy_close, ew.net.index, base_cost) if spy_close is not None else None

    rows = []
    for ph in PHASES:
        i = _phase(ic, ph)
        row = {"phase": ph, "ic_days": len(i), "IC": float(i.mean()) if len(i) else np.nan,
               "IC_t_cluster": clustered_t(i), "IC_t_nonoverlap": nonoverlap_t(i),
               "IC_pos_rate": float((i > 0).mean()) if len(i) else np.nan}
        for s, x in seed_ic.items():
            row[f"IC_seed{s}"] = float(_phase(x, ph).mean())
        if log is not None and len(log):
            lg = log if ph == "all" else log[log["phase"] == ph]
            row["train_IC"] = float(lg["train_ic"].mean()) if len(lg) else np.nan
            row["overfit_x"] = overfit_ratio(row["train_IC"], row["IC"])
        for c, r in bt.items():
            s = perf_stats(_phase(r.net, ph))
            k = f"{c * 100:.2f}%"
            row.update({f"CAGR_{k}": s["CAGR"], f"Sharpe_{k}": s["Sharpe"]})
            if c == base_cost:
                row.update({"vol": s["vol"], "MDD": s["MDD"], "days": s["days"],
                            "turnover_yr": float(_phase(r.turnover, ph).sum() / max(s["days"], 1) * 252)})
        net, base = _phase(bt[base_cost].net, ph), _phase(ew.net, ph)
        row["Sharpe_delay2"] = sharpe(_phase(delayed.net, ph))
        row["LS_Sharpe"] = sharpe(_phase(ls.net, ph))
        row["LS_gross_ann"] = float(_phase(ls.gross, ph).mean() * 252) if len(net) else np.nan
        e = perf_stats(base)
        row.update({"EW_CAGR": e["CAGR"], "EW_Sharpe": e["Sharpe"], "EW_MDD": e["MDD"]})
        b = bootstrap_sharpe_prob(net, base)
        row.update({"P_sharpe_gt_EW": b["prob"], "sharpe_diff_EW": b["diff"]})
        # 참고용(판정에는 쓰지 않음): 기준선 쪽 비용 때문에 모델이 유리해 보이는지 확인
        base0 = _phase(ew0.net, ph)
        e0 = perf_stats(base0)
        row.update({"EW_nocost_CAGR": e0["CAGR"], "EW_nocost_Sharpe": e0["Sharpe"],
                    "P_sharpe_gt_EW_nocost": bootstrap_sharpe_prob(net, base0)["prob"]})
        nn_, nh = _phase(n_names, ph), _phase(bt[base_cost].n_held, ph)
        row.update({"n_tickers_median": float(nn_.median()) if len(nn_) else np.nan,
                    "n_held_median": float(nh.median()) if len(nh) else np.nan})
        if spy is not None:
            sp = perf_stats(_phase(spy, ph))
            row.update({"SPY_CAGR": sp["CAGR"], "SPY_Sharpe": sp["Sharpe"], "SPY_MDD": sp["MDD"],
                        "P_sharpe_gt_SPY": bootstrap_sharpe_prob(net, _phase(spy, ph))["prob"]})
        row["deflated_sharpe"] = deflated_sharpe(net, n_trials)
        row["n_trials"] = n_trials
        rows.append(row)
    return pd.DataFrame(rows), yearly_ic(ic).rename("IC").to_frame()


def evaluate_period(preds, label, panel, start, end=None, signal_dates=None, base_cost=0.0010, name=None):
    """임의 기간 [start, end] 에서 한 모델의 지표 한 행. 여러 모델을 같은 신호일로 나란히 비교할 때 쓴다.

    signal_dates: 공통 신호일 목록(예: splits.rebalance_dates(calendar), 또는 Kronos 파일의 날짜).
                  None 이면 이 예측 파일에서 기간 안에 있는 모든 날짜.
    IC 도 포트폴리오도 기간 안의 신호일만 쓴다. 신호일이 5거래일 간격이면 정답 구간이 겹치지 않으므로
    IC 의 t 는 단순 t 이고(연도 군집은 짧은 기간에 군집이 모자라 쓰지 않음), IC 평균의 블록 부트스트랩
    구간(블록 4개 = 약 20거래일)을 함께 낸다. 동일비중 기준선도 같은 신호일로 다시 맞춘다.
    """
    from .metrics import bootstrap_mean_ci
    p = combine_seeds(preds)
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else p["date"].max()
    sig = pd.DatetimeIndex(np.unique(p["date"])) if signal_dates is None else pd.DatetimeIndex(signal_dates)
    sig = sig[(sig >= start) & (sig <= end)]
    missing = int((~sig.isin(p["date"])).sum())
    sig = sig[sig.isin(p["date"])]
    q = p[p["date"].isin(sig)]
    lab = label[["date", "ticker", "y5"]].copy()
    lab["date"] = pd.to_datetime(lab["date"]).astype("datetime64[ns]")
    ic = ic_by_date(q.merge(lab, on=["date", "ticker"], how="left"))
    b = bootstrap_mean_ci(ic.to_numpy())
    row = {"model": name, "start": str(start.date()), "end": str(end.date()), "signal_days": len(sig),
           "signal_days_without_pred": missing, "ic_days": len(ic),
           "n_tickers_median": float(q.groupby("date")["ticker"].size().median()) if len(q) else np.nan,
           "IC": b["mean"], "IC_t_simple": nonoverlap_t(ic, 1), "IC_lo5": b["lo"], "IC_hi95": b["hi"],
           "IC_p_pos": b["p_pos"], "IC_pos_rate": float((ic > 0).mean()) if len(ic) else np.nan}
    if len(sig) == 0:
        return row
    close = close_wide(panel)
    q0 = q.assign(seed=0)
    kw = dict(close=close, signal_dates=sig)
    top = backtest_preds(q0, panel, cost=base_cost, **kw)
    ew = backtest_preds(q0, panel, cost=base_cost, side="all", **kw)
    ew0 = backtest_preds(q0, panel, cost=0.0, side="all", **kw)   # 참고: 비용을 물리지 않은 기준선
    s, e, e0 = perf_stats(top.net), perf_stats(ew.net), perf_stats(ew0.net)
    bs = bootstrap_sharpe_prob(top.net, ew.net)
    row.update({"CAGR": s["CAGR"], "vol": s["vol"], "Sharpe": s["Sharpe"], "MDD": s["MDD"], "days": s["days"],
                "turnover_yr": top.turnover_per_year(), "n_held_median": float(top.n_held.median()),
                "Sharpe_delay2": sharpe(backtest_preds(q0, panel, cost=base_cost, delay=2, **kw).net),
                "LS_Sharpe": sharpe(long_short(q0, panel, cost=base_cost, **kw).net),
                "EW_CAGR": e["CAGR"], "EW_Sharpe": e["Sharpe"], "EW_MDD": e["MDD"],
                "P_sharpe_gt_EW": bs["prob"], "sharpe_diff_EW": bs["diff"],
                "EW_nocost_CAGR": e0["CAGR"], "EW_nocost_Sharpe": e0["Sharpe"],
                "P_sharpe_gt_EW_nocost": bootstrap_sharpe_prob(top.net, ew0.net)["prob"]})
    for c in COSTS:
        if c != base_cost:
            row[f"Sharpe_{c * 100:.2f}%"] = sharpe(backtest_preds(q0, panel, cost=c, **kw).net)
    return row


def compare_period(pred_by_model, label, panel, start, end=None, signal_dates=None, base_cost=0.0010):
    """{모델 이름: 예측} -> 모델별 한 행 표. 신호일은 모든 모델에 예측이 있는 날짜로 맞춘다(공통 격자).

    signal_dates 를 주면 그 안에서, 안 주면 모델들의 예측 날짜 교집합에서 고른다.
    """
    common = None
    for p in pred_by_model.values():
        d = pd.DatetimeIndex(np.unique(pd.to_datetime(p["date"]).astype("datetime64[ns]")))
        common = d if common is None else common.intersection(d)
    if signal_dates is not None:
        common = common.intersection(pd.DatetimeIndex(signal_dates))
    rows = [evaluate_period(p, label, panel, start, end, common, base_cost, name=m) for m, p in pred_by_model.items()]
    return pd.DataFrame(rows)


# ---- 연구 22: 구성별 평가 (22_ETF재시험_설계서.md §4·§6) ----

CONFIGS22 = {"T30-5": {"frac": 0.3, "hold": 5}, "T30-20": {"frac": 0.3, "hold": 20}}   # §4
N_TRIALS22 = 12                                                                          # §4: 6 + 연구 21의 6
GROUPS22 = {                                                                             # §2 U3 명단 그대로
    "국가": ["EWI", "EWP", "EWQ", "EWL", "EWD", "EWN", "EWK", "EWO", "EWM", "EZA", "ILF", "EPP", "EZU"],
    "업종": ["IBB", "IYT", "IYZ", "SMH", "XHB", "XRT", "KBE", "KRE", "XME", "XBI", "ITB", "IGV"],
    "규모스타일": ["MDY", "IJR", "IWF", "IWD", "IWN", "IWO"],
    "자산군": ["SHY", "TIP", "AGG", "SLV", "DBC", "USO"],
}


def group_ic(j, groups=GROUPS22, min_n=5):
    """묶음 안에서 날짜별 순위상관 -> {묶음: 날짜 색인 IC}. 묶음 밖 종목은 버린다.

    종목이 min_n 미만인 날은 빠진다(ic_by_date 규칙). 6종목 묶음은 초기 창에서 날짜가 적을 수 있다.
    """
    g = {t: k for k, v in groups.items() for t in v}
    j = j.assign(group=j["ticker"].map(g)).dropna(subset=["group"])
    return {k: ic_by_date(j[j["group"] == k], min_n=min_n) for k in groups}


def _ic_row(i):
    return {"ic_days": len(i), "IC": float(i.mean()) if len(i) else np.nan,
            "IC_t_cluster": clustered_t(i), "IC_t_nonoverlap": nonoverlap_t(i),
            "IC_pos_rate": float((i > 0).mean()) if len(i) else np.nan}


def evaluate_config(preds, label, panel, spy_close=None, configs=CONFIGS22, n_trials=N_TRIALS22, base_cost=0.0010,
                    groups=GROUPS22):
    """연구 22 판정 재료. 씨앗 평균(combine_seeds) 뒤 계산한다.

    -> (summary: (구성, 구간)별 한 행, yearly: 연도별 IC, group: (묶음, 구간)별 IC)
    IC 는 y5 예측력이라 구성과 무관하다(구성별 행에 같은 값이 반복된다).
    기준선: 같은 구성(같은 hold·신호일)의 동일비중(side="all"), SPY 보유.
    씨앗이 여럿이면 평균 순위를 소수 12자리로 반올림한다. 같은 순위 합이 부동소수 끝자리로 갈리는 것을 막아
    동점은 IC 에서 평균 순위, 종목 선택에서 종목명 순서가 되게 한다(연구 21 evaluate_preds 는 반올림 없음).
    """
    p = combine_seeds(preds)
    if preds["seed"].nunique() > 1:
        p["pred"] = p["pred"].round(12)
    lab = label[["date", "ticker", "y5"]].copy()
    lab["date"] = pd.to_datetime(lab["date"]).astype("datetime64[ns]")
    j = p.merge(lab, on=["date", "ticker"], how="left")
    ic = ic_by_date(j)
    gic = group_ic(j, groups) if groups else {}
    close = close_wide(panel)
    p0 = p.assign(seed=0)
    n_names = p.groupby("date")["ticker"].size()

    rows = []
    for name, cfg in configs.items():
        kw = dict(close=close, frac=cfg["frac"], hold=cfg["hold"])
        bt = {c: backtest_preds(p0, panel, cost=c, **kw) for c in COSTS}
        delayed = backtest_preds(p0, panel, cost=base_cost, delay=2, **kw)
        ew = backtest_preds(p0, panel, cost=base_cost, side="all", **kw)
        spy = buy_hold(spy_close, ew.net.index, base_cost) if spy_close is not None else None
        for ph in PHASES:
            row = {"config": name, "frac": cfg["frac"], "hold": cfg["hold"], "phase": ph, **_ic_row(_phase(ic, ph))}
            for c, r in bt.items():
                s = perf_stats(_phase(r.net, ph))
                k = f"{c * 100:.2f}%"
                row.update({f"CAGR_{k}": s["CAGR"], f"Sharpe_{k}": s["Sharpe"]})
                if c == base_cost:
                    row.update({"vol": s["vol"], "MDD": s["MDD"], "days": s["days"],
                                "turnover_yr": float(_phase(r.turnover, ph).sum() / max(s["days"], 1) * 252)})
            net, base = _phase(bt[base_cost].net, ph), _phase(ew.net, ph)
            row["Sharpe_delay2"] = sharpe(_phase(delayed.net, ph))
            e = perf_stats(base)
            row.update({"EW_CAGR": e["CAGR"], "EW_Sharpe": e["Sharpe"], "EW_MDD": e["MDD"],
                        "EW_turnover_yr": float(_phase(ew.turnover, ph).sum() / max(e["days"], 1) * 252)})
            b = bootstrap_sharpe_prob(net, base)
            row.update({"P_sharpe_gt_EW": b["prob"], "sharpe_diff_EW": b["diff"]})
            if spy is not None:
                sp = perf_stats(_phase(spy, ph))
                row.update({"SPY_CAGR": sp["CAGR"], "SPY_Sharpe": sp["Sharpe"], "SPY_MDD": sp["MDD"],
                            "P_sharpe_gt_SPY": bootstrap_sharpe_prob(net, _phase(spy, ph))["prob"]})
            nn_, nh = _phase(n_names, ph), _phase(bt[base_cost].n_held, ph)
            row.update({"n_tickers_median": float(nn_.median()) if len(nn_) else np.nan,
                        "n_held_median": float(nh.median()) if len(nh) else np.nan,
                        "rebalances": int(len(nh))})
            row["deflated_sharpe"] = deflated_sharpe(net, n_trials)
            row["n_trials"] = n_trials
            rows.append(row)

    grows = [{"group": k, "phase": ph, "n_tickers_max": int(len(groups[k])), **_ic_row(_phase(x, ph))}
             for k, x in gic.items() for ph in PHASES]
    return pd.DataFrame(rows), yearly_ic(ic).rename("IC").to_frame(), pd.DataFrame(grows)
