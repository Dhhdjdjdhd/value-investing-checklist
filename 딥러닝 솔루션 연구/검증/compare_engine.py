"""엔진(dlsol) vs 독립 구현(verify_engine.py) 대조 (작업자 A, 3단계).

    py -3.12 검증/compare_engine.py      # → data/verify/compare.json, 화면 출력

엔진 쪽은 dlsol 공개 함수(make_windows, rebalance_dates, backtest_preds, evaluate_preds, ic_by_date,
clustered_t, perf_stats)만 부른다. 패키지 코드는 고치지 않는다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import verify_engine as V  # noqa: E402
from dlsol.backtest import backtest_preds, close_wide  # noqa: E402
from dlsol.data import DataSource, shuffle_within_date  # noqa: E402
from dlsol.evaluate import evaluate_preds  # noqa: E402
from dlsol.metrics import clustered_t, ic_by_date, perf_stats  # noqa: E402
from dlsol.splits import make_windows, rebalance_dates  # noqa: E402


def cluster_t_textbook(ic):
    """독립: 상수만 있는 회귀의 연도 군집 표준오차(CR1 소표본 보정 G/(G-1)만)."""
    x = ic.to_numpy()
    e = x - x.mean()
    s = pd.Series(e).groupby(ic.index.year.to_numpy()).sum().to_numpy()
    G, n = len(s), len(x)
    return float(x.mean() / np.sqrt(G / (G - 1) * (s ** 2).sum() / n ** 2))


def series_diff(a, b):
    """공통 날짜의 일간 수익률 최대 절대 차와, 한쪽에만 있는 날짜 수."""
    common = a.index.intersection(b.index)
    return dict(max_abs=float((a[common] - b[common]).abs().max()), n_common=int(len(common)),
                only_engine=[str(d.date()) for d in a.index.difference(b.index)][:5] + (["…"] if len(a.index.difference(b.index)) > 5 else []),
                n_only_engine=int(len(a.index.difference(b.index))), n_only_indep=int(len(b.index.difference(a.index))))


def run(u, name):
    src = DataSource(u, "tab")
    panel, label = src.panel, src.label
    preds = pd.read_parquet(V.OUT / f"pred_{name}_{u}.parquet")
    close = close_wide(panel)
    cal = close.index
    ind = json.loads((V.OUT / f"indep_{name}_{u}.json").read_text(encoding="utf-8"))
    out = {"universe": u, "signal": name}

    # 1. 창
    ew_ = make_windows(cal)
    rows = []
    for w, iw in zip(ew_, ind["windows"]):
        rows.append(dict(window=w.number, phase=w.phase, test_year=w.test_year,
                         eng_train_start=str(w.fit_dates[0].date()), ind_train_start=iw["train_start"],
                         eng_usable_end=str(w.valid_dates[-1].date()), ind_train_end=iw["train_end"],
                         eng_valid=f"{w.valid_dates[0].date()}~{w.valid_dates[-1].date()}({len(w.valid_dates)})",
                         eng_test=f"{w.test_dates[0].date()}~{w.test_dates[-1].date()}({len(w.test_dates)})",
                         ind_test=f"{iw['test_start']}~{iw['test_end']}({iw['n_test']})"))
    out["windows"] = rows
    out["n_windows"] = [len(ew_), len(ind["windows"])]
    # 2. 신호 격자
    g_eng = rebalance_dates(cal)
    g_ind = V.grid(cal, V.windows(cal))
    sig_eng = pd.DatetimeIndex(np.unique(preds["date"]))[::5]      # backtest_preds 기본 동작
    out["grid"] = dict(eng_rebalance=len(g_eng), eng_backtest=len(sig_eng), indep=len(g_ind),
                       same_rebalance=bool(g_eng.equals(g_ind)), same_backtest=bool(sig_eng.equals(g_ind)),
                       first=str(g_ind[0].date()), last=str(g_ind[-1].date()))
    # 3. IC
    j = preds.merge(label[["date", "ticker", "y5"]], on=["date", "ticker"], how="left")
    ic = ic_by_date(j)
    out["ic"] = dict(eng_days=len(ic), ind_days=ind["ic"]["all"]["n_days"],
                     eng_mean=float(ic.mean()), ind_mean=ind["ic"]["all"]["ic_mean"],
                     eng_t_cluster=clustered_t(ic), ind_t_cluster_textbook=cluster_t_textbook(ic),
                     ind_t_yearmeans=ind["ic"]["all"]["t_year"],
                     eng_dev=float(ic[ic.index.year <= 2018].mean()), ind_dev=ind["ic"]["dev"]["ic_mean"],
                     eng_conf=float(ic[ic.index.year >= 2019].mean()), ind_conf=ind["ic"]["conf"]["ic_mean"])
    # 정답 섞기(엔진 함수로): 같은 날 정답 셔플 → IC
    sh = shuffle_within_date(label[["date", "ticker", "y5", "y5_rank"]], seed=0)
    ic_sh = ic_by_date(preds.merge(sh[["date", "ticker", "y5"]], on=["date", "ticker"], how="left"))
    out["ic_shuffled"] = dict(eng_mean=float(ic_sh.mean()), eng_t_cluster=clustered_t(ic_sh),
                              ind_mean=ind["ic_shuffled"]["ic_mean"], ind_t_yearmeans=ind["ic_shuffled"]["t_year"])
    # 4. 포트폴리오: 일간 수익률 직접 대조
    pw = preds.pivot(index="date", columns="ticker", values="pred").reindex(index=cal, columns=close.columns)
    port = {}
    for side, base in (("top", False), ("all", True)):
        for delay in (1, 2):
            for c in (0.0, 0.0005, 0.001, 0.002):
                e = backtest_preds(preds, panel, cost=c, delay=delay, side=side, close=close)
                s, tn = V.simulate(close, pw, g_ind, c, delay, baseline=base)
                d = series_diff(e.net, s)
                d.update(eng_turnover=float(e.turnover.sum()), ind_turnover=tn,
                         eng=perf_stats(e.net.to_numpy()), ind={k: v for k, v in V.perf(s, tn).items()
                                                                if k in ("cagr", "sharpe", "mdd", "vol", "n_days")})
                # 같은 날짜 범위로 맞춘 독립 성과(엔진 색인으로 자름, 엔진에만 있는 앞날은 수익 0)
                s2 = s.reindex(e.net.index).fillna(0.0)
                d["ind_on_eng_index"] = perf_stats(s2.to_numpy())
                port[f"{side}_d{delay}_c{c}"] = d
    out["portfolio"] = port
    # 5. evaluate_preds 요약(엔진 CLI 와 같은 경로)
    summ, yearly = evaluate_preds(preds, label, panel)
    out["engine_summary"] = summ.set_index("phase").to_dict(orient="index")
    out["engine_yearly_ic"] = {int(k): float(v) for k, v in yearly["IC"].items()}
    out["indep_portfolio"] = ind["portfolio"]
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}
    for u in ("u1", "u2"):
        for name in ("mom", "rnd"):
            r = run(u, name)
            res[f"{name}_{u}"] = r
            p = r["portfolio"]
            print(u, name, "창", r["n_windows"], "격자", r["grid"], flush=True)
            print("  IC", {k: round(v, 6) if isinstance(v, float) else v for k, v in r["ic"].items()})
            print("  섞기", {k: round(v, 5) for k, v in r["ic_shuffled"].items()})
            for k, d in p.items():
                print(f"  {k}: 최대차 {d['max_abs']:.2e} 공통 {d['n_common']} 엔진만 {d['n_only_engine']} 독립만 {d['n_only_indep']} "
                      f"회전 {d['eng_turnover']:.4f}/{d['ind_turnover']:.4f} Sharpe {d['eng']['Sharpe']:.5f}/"
                      f"{d['ind']['sharpe']:.5f}/{d['ind_on_eng_index']['Sharpe']:.5f} "
                      f"MDD {d['eng']['MDD']:.5f}/{d['ind']['mdd']:.5f}/{d['ind_on_eng_index']['MDD']:.5f}", flush=True)
    (V.OUT / "compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
