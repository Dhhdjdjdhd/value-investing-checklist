"""엔진 통계·기간 비교·씨앗 합치기 대조 (작업자 A, 3단계 추가). 실제 모델 예측 파일은 쓰지 않는다.

    py -3.12 검증/verify_stats.py      # → data/verify/stats_check.json

입력: verify_engine.py 가 만든 검증용 신호(pred_mom·pred_rnd)와 합성 표.
2. bootstrap_sharpe_prob·bootstrap_mean_ci(짝지은 원형 블록 부트스트랩)·deflated_sharpe 독립 재계산
3. evaluate_period·compare_period (2024-07-01 이후, 표준 5일 격자)
4. combine_seeds(씨앗별 날짜 순위 평균)·ensemble(모델 순위 평균) — 합성 파일
"""
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import verify_engine as V  # noqa: E402
from dlsol.data import DataSource  # noqa: E402
from dlsol.evaluate import compare_period, evaluate_period  # noqa: E402
from dlsol.lock import run_lock  # noqa: E402
from dlsol.metrics import bootstrap_mean_ci, bootstrap_sharpe_prob, deflated_sharpe  # noqa: E402
from dlsol.preds import combine_seeds, ensemble  # noqa: E402
from dlsol.splits import rebalance_dates  # noqa: E402

START = "2024-07-01"
EULER = 0.5772156649015329


# ------------------------------------------------------------------ 독립 통계
def sharpe(r):
    r = np.asarray(r, float)
    return r.mean() / r.std(ddof=1) * sqrt(252)


def boot_prob(a, b, block=20, n=2000, seed=123):
    """독립: 같은 날짜 블록으로 두 수익률을 함께 다시 뽑아 Sharpe(a) > Sharpe(b) 비율."""
    rng = np.random.default_rng(seed)
    T = len(a)
    k = int(np.ceil(T / block))
    wins = 0
    for _ in range(n):
        starts = rng.integers(0, T, k)
        idx = ((starts[:, None] + np.arange(block)) % T).ravel()[:T]
        wins += sharpe(a[idx]) > sharpe(b[idx])
    return wins / n


def boot_mean(x, block=4, n=2000, seed=123):
    rng = np.random.default_rng(seed)
    T = len(x)
    k = int(np.ceil(T / block))
    m = np.empty(n)
    for i in range(n):
        idx = ((rng.integers(0, T, k)[:, None] + np.arange(block)) % T).ravel()[:T]
        m[i] = x[idx].mean()
    return dict(lo=float(np.quantile(m, 0.05)), hi=float(np.quantile(m, 0.95)), p_pos=float((m > 0).mean()))


def dsr(r, N, trial_sharpes=None):
    """독립: Bailey & López de Prado (2014) 식. 하루 단위 SR, 비초과 첨도. N=1 이면 SR0 = 0 (PSR)."""
    r = np.asarray(r, float)
    T = len(r)
    m, s = r.mean(), r.std(ddof=1)
    sr = m / s
    z = (r - m)
    m2 = (z ** 2).mean()
    g3 = (z ** 3).mean() / m2 ** 1.5
    g4 = (z ** 4).mean() / m2 ** 2
    V_ = np.var(np.asarray(trial_sharpes) / sqrt(252), ddof=1) if trial_sharpes is not None else 1 / (T - 1)
    sr0 = 0.0 if N == 1 else sqrt(V_) * ((1 - EULER) * norm.ppf(1 - 1 / N) + EULER * norm.ppf(1 - 1 / (N * np.e)))
    zstat = (sr - sr0) * sqrt(T - 1) / sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return 0.5 * (1 + erf(zstat / sqrt(2)))


def perf(s):
    eq = (1 + s).cumprod()
    peak = np.maximum(eq.cummax(), 1.0)
    return dict(CAGR=float(eq.iloc[-1] ** (252 / len(s)) - 1), Sharpe=float(sharpe(s)), MDD=float((eq / peak - 1).min()))


# ------------------------------------------------------------------ 2
def part2():
    out = {}
    for u in ("u1", "u2"):
        close = V.load_panel(u)
        cal = close.index
        g = V.grid(cal, V.windows(cal))
        for name in ("mom", "rnd"):
            pr = pd.read_parquet(V.OUT / f"pred_{name}_{u}.parquet")
            pw = pr.pivot(index="date", columns="ticker", values="pred").reindex(index=cal, columns=close.columns)
            top, _ = V.simulate(close, pw, g, 0.001)
            ew, _ = V.simulate(close, pw, g, 0.001, baseline=True)
            a, b = top.to_numpy(), ew.to_numpy()
            e = bootstrap_sharpe_prob(top, ew)
            row = dict(eng_prob=e["prob"], ind_prob=boot_prob(a, b), eng_diff=e["diff"], ind_diff=sharpe(a) - sharpe(b))
            ys = []
            for N, ts in ((1, None), (10, None), (100, None), (10, [0.2, 0.5, 0.9, 1.1, 0.3, 0.7])):
                ys.append(dict(N=N, trial=ts is not None, eng=deflated_sharpe(a, N, ts), ind=dsr(a, N, ts)))
            row["dsr"] = ys
            ic = pd.Series(np.random.default_rng(5).standard_normal(150) * 0.05 + 0.01)
            em, im = bootstrap_mean_ci(ic.to_numpy()), boot_mean(ic.to_numpy())
            row["mean_ci"] = dict(eng=em, ind=im)
            out[f"{name}_{u}"] = row
    return out


# ------------------------------------------------------------------ 3
def indep_period(close, pr, label_w, sig, cost=0.001):
    """독립 evaluate_period: 신호일 sig 만으로 IC·포트폴리오. 수익률은 첫 신호일(0)부터(1차 대조에서 확인한 엔진 관례)."""
    cal = close.index
    pw = pr.pivot(index="date", columns="ticker", values="pred").reindex(index=cal, columns=close.columns)
    ic = V.spearman_by_date(pw.loc[sig], label_w.loc[sig])
    ic = ic[pw.loc[ic.index].notna().sum(1) >= 5]

    def run(c, delay=1, base=False, w=pw, turn=False):
        s, t = V.simulate(close, w, sig, c, delay, baseline=base, daily_turn=turn)
        idx = cal[cal.get_loc(sig[0]):min(len(cal), cal.get_loc(sig[-1]) + delay + 5 + 1)]
        s = s.reindex(idx).fillna(0.0)
        return (s, t.reindex(idx).fillna(0.0)) if turn else (s, t)

    top, tt = run(cost, turn=True)
    ew, _ = run(cost, base=True)
    ew0, _ = run(0.0, base=True)
    d2, _ = run(cost, delay=2)
    tg, tturn = run(0.0, turn=True)
    bg, bturn = run(0.0, w=-pw, turn=True)
    ls = (tg - bg) - cost * (tturn + bturn)
    p = perf(top)
    held = [max(1, int(round(0.1 * pw.loc[d].notna().sum()))) for d in sig]
    row = dict(signal_days=len(sig), ic_days=len(ic), IC=float(ic.mean()),
               IC_t_simple=float(ic.mean() / ic.std(ddof=1) * sqrt(len(ic))),
               CAGR=p["CAGR"], Sharpe=p["Sharpe"], MDD=p["MDD"], turnover_yr=float(tt.sum() / (len(top) / 252)),
               n_held_median=float(np.median(held)), Sharpe_delay2=float(sharpe(d2)), LS_Sharpe=float(sharpe(ls)),
               EW_Sharpe=float(sharpe(ew)), EW_nocost_Sharpe=float(sharpe(ew0)),
               P_sharpe_gt_EW=boot_prob(top.to_numpy(), ew.to_numpy()))
    for c in (0.0005, 0.002):
        row[f"Sharpe_{c * 100:.2f}%"] = float(sharpe(run(c)[0]))
    b = boot_mean(ic.to_numpy())
    row.update(IC_lo5=b["lo"], IC_hi95=b["hi"], IC_p_pos=b["p_pos"])
    return row


KEYS3 = ["signal_days", "ic_days", "IC", "IC_t_simple", "CAGR", "Sharpe", "MDD", "turnover_yr", "n_held_median",
         "Sharpe_delay2", "LS_Sharpe", "EW_Sharpe", "EW_nocost_Sharpe", "Sharpe_0.05%", "Sharpe_0.20%",
         "P_sharpe_gt_EW", "IC_lo5", "IC_hi95", "IC_p_pos"]


def part3():
    out = {}
    for u in ("u1", "u2"):
        src = DataSource(u, "seq")
        close = V.load_panel(u)
        cal = close.index
        y, _ = V.labels(close)
        grid = V.grid(cal, V.windows(cal))
        eng_grid = rebalance_dates(src.calendar)
        sig = grid[grid >= START]
        preds = {n: pd.read_parquet(V.OUT / f"pred_{n}_{u}.parquet") for n in ("mom", "rnd")}
        for n, pr in preds.items():
            e = evaluate_period(pr, src.label, src.panel, START, signal_dates=eng_grid, name=n)
            i = indep_period(close, pr, y, sig)
            out[f"period_{n}_{u}"] = {k: (e.get(k), i.get(k)) for k in KEYS3}
        # compare_period: 주 1회 파일(격자 날짜 중 하나 걸러)과 일별 파일 → 공통 신호일 = 격자 ∩ 둘의 날짜
        weekly = preds["rnd"][preds["rnd"]["date"].isin(sig[::2])]
        t = compare_period({"mom": preds["mom"], "rnd_weekly": weekly}, src.label, src.panel, START,
                           signal_dates=eng_grid).set_index("model")
        common = sig[::2]
        for n, pr in (("mom", preds["mom"]), ("rnd_weekly", weekly)):
            i = indep_period(close, pr, y, common)
            out[f"compare_{n}_{u}"] = {k: (t.loc[n].get(k), i.get(k)) for k in KEYS3}
    return out


# ------------------------------------------------------------------ 4
def synth():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=6)
    tick = [f"T{i}" for i in range(8)]
    rows = []
    for s in range(3):
        for d in dates:
            for t in tick:
                if s == 2 and t in ("T0", "T1") and d == dates[0]:
                    continue                       # 씨앗 2 에만 빠진 행
                v = float(rng.integers(0, 4)) if t in ("T2", "T3") else float(rng.standard_normal())   # 동점 포함
                if s == 1 and t == "T4" and d == dates[1]:
                    v = np.nan                     # NaN 예측
                rows.append((d, t, v, 0, s))
    return pd.DataFrame(rows, columns=["date", "ticker", "pred", "window", "seed"])


def ind_combine(p):
    p = p.dropna(subset=["pred"]).copy()
    p["r"] = np.nan
    for _, idx in p.groupby(["seed", "date"]).groups.items():
        x = p.loc[idx, "pred"].to_numpy()
        p.loc[idx, "r"] = rankdata(x, method="average") / len(x)
    return p.groupby(["date", "ticker"])["r"].mean()


def part4():
    out = {}
    p = synth()
    e = combine_seeds(p).set_index(["date", "ticker"])["pred"]
    i = ind_combine(p)
    out["combine_max_abs_diff"] = float((e - i.reindex(e.index)).abs().max())
    out["combine_rows"] = [int(len(e)), int(len(i))]
    out["combine_missing_rows_use_available_seeds"] = bool(np.isclose(e.loc[(p.date.min(), "T0")], i.loc[(p.date.min(), "T0")]))
    # 단일 씨앗이면 원래 점수 그대로
    one = p[p.seed == 0]
    out["combine_single_seed_identity"] = float((combine_seeds(one).set_index(["date", "ticker"])["pred"]
                                                - one.set_index(["date", "ticker"])["pred"]).abs().max())
    # ens: 모델 3개(씨앗 하나씩), 모델마다 빠진 행이 다름
    rng = np.random.default_rng(3)
    base = p[p.seed == 0].drop(columns="seed")
    ms = []
    for k in range(3):
        m = base.assign(pred=rng.standard_normal(len(base)), seed=0)
        ms.append(m.drop(index=m.sample(n=4, random_state=k).index))
    e = ensemble(ms).set_index(["date", "ticker"])["pred"]

    def pct(df):
        return df.groupby("date")["pred"].transform(lambda x: pd.Series(rankdata(x) / len(x), index=x.index))
    # 정의 A: 모델별로 자기 행 전체에서 순위 → 교집합 → 평균 / 정의 B: 교집합 먼저 → 순위 → 평균
    ra = [m.assign(r=pct(m)).set_index(["date", "ticker"])["r"] for m in ms]
    common = ra[0].index.intersection(ra[1].index).intersection(ra[2].index)
    A = sum(r.loc[common] for r in ra) / 3
    inter = [m.set_index(["date", "ticker"]).loc[common].reset_index() for m in ms]
    rb = [m.assign(r=pct(m)).set_index(["date", "ticker"])["r"] for m in inter]
    B = sum(r.loc[common] for r in rb) / 3
    out["ens_rows"] = [int(len(e)), int(len(common))]
    out["ens_vs_rank_before_join"] = float((e - A.reindex(e.index)).abs().max())
    out["ens_vs_rank_after_join"] = float((e - B.reindex(e.index)).abs().max())
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with run_lock("A", "엔진 통계 대조(검증용 신호, 성적 계산 없음)"):
        res = {"part2": part2(), "part3": part3(), "part4": part4()}
    (V.OUT / "stats_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for k, v in res["part2"].items():
        print("2", k, {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "dsr"})
        for d in v["dsr"]:
            print("   dsr", d)
    for k, v in res["part3"].items():
        bad = {kk: vv for kk, vv in v.items() if not (vv[0] == vv[1] or (vv[0] is not None and vv[1] is not None and abs(float(vv[0]) - float(vv[1])) < 1e-9))}
        print("3", k, "1e-9 넘게 다른 항목:", {kk: (round(float(a), 6), round(float(b), 6)) for kk, (a, b) in bad.items()})
    print("4", res["part4"])
