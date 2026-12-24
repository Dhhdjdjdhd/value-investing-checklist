"""엔진 독립 검증용 별도 구현 (작업자 A, 3단계). dlsol 패키지를 import 하지 않는다.

근거: 00_연구설계서.md §3·§5, 작업로그 [매니저] 2026-12-19 계약 보완.
설계서에 없는 세부는 작업로그 [C] 1단계 기록의 규칙을 따랐다(상위 10% 종목 수, 비용식, 가격 빠진 날 처리).

    py -3.12 검증/verify_engine.py preds     # 검증용 신호 파일 생성 (모멘텀·무작위) → data/verify/
    py -3.12 검증/verify_engine.py run       # 독립 구현으로 평가 → data/verify/indep_<신호>_<u>.json

정의
- 창: 테스트 시작 Y = 2009, 2011, …, 2025. 테스트 = Y-01-01 ~ (Y+1)-12-31. 학습 = 직전 8년(Y-8 ~ Y-1),
  학습 마지막 6거래일 제외(퍼징).
- 신호 격자: 첫 테스트일(2009년 첫 거래일)부터 5거래일마다. 창 경계에서 다시 세지 않는다.
- 정답: y5[t] = close[t+6]/close[t+1] − 1 (그 종목의 행 기준), y5_rank = 같은 날 순위를 [−0.5, 0.5]로.
- IC: 날짜별 스피어먼(pred, y5). t = 연도 군집(연도 평균 IC들의 평균 / 표준오차), 참고로 5일 간격 단순 t.
- 포트폴리오: 격자일 t의 pred 상위 k = max(1, round(0.1·n)) 동일비중, t+1 종가 체결(지연 시 t+2), 다음 체결까지 보유,
  비중은 가격 따라 흐름. 비용 = 편도율 × Σ|목표 비중 − 체결 직전 비중|, 체결일 수익에서 뺌.
  기준선 = 그날 pred 있는 종목 전부 동일비중, 같은 일정·같은 비용.
- 가격이 빠진 날은 직전 종가를 이어 씀(수익 0).
- Sharpe = 일간 평균/표준편차 × √252, CAGR = 누적^(252/일수) − 1, MDD = 누적 고점 대비 최대 하락.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "verify"
YEARS = list(range(2009, 2026, 2))
PURGE = 6
STEP = 5
COSTS = (0.0005, 0.0010, 0.0020)


# ------------------------------------------------------------------ 기본 재료
def load_panel(u):
    p = pd.read_parquet(DATA / f"panel_{u}.parquet", columns=["date", "ticker", "close"])
    return p.pivot(index="date", columns="ticker", values="close").sort_index()


def windows(cal):
    out = []
    for i, y in enumerate(YEARS):
        tr = cal[(cal >= f"{y - 8}-01-01") & (cal <= f"{y - 1}-12-31")]
        te = cal[(cal >= f"{y}-01-01") & (cal <= f"{y + 1}-12-31")]
        out.append(dict(window=i, test_year=y, train_start=tr[0], train_end=tr[-PURGE - 1],
                        purged=[str(d.date()) for d in tr[-PURGE:]], test_start=te[0], test_end=te[-1],
                        n_test=len(te)))
    return out


def grid(cal, wins):
    """첫 테스트일부터 5거래일마다(경계에서 안 끊음), 마지막 테스트일까지."""
    s = cal.get_loc(wins[0]["test_start"])
    e = cal.get_loc(wins[-1]["test_end"])
    return cal[s:e + 1:STEP]


def labels(close):
    """종목의 '행' 기준: 그 종목에 가격이 있는 날들만 이어 붙여 t+1, t+6 을 센다."""
    ys = {}
    for tk in close.columns:
        c = close[tk].dropna()
        ys[tk] = c.shift(-6) / c.shift(-1) - 1
    y = pd.DataFrame(ys).reindex(close.index)
    rank = y.rank(axis=1, method="average")
    n = y.notna().sum(1)
    yr = (rank.sub(1)).div((n - 1).replace(0, np.nan), axis=0) - 0.5
    return y, yr


# ------------------------------------------------------------------ 신호
def make_preds():
    OUT.mkdir(parents=True, exist_ok=True)
    for u in ("u1", "u2"):
        close = load_panel(u)
        cal = close.index
        wins = windows(cal)
        rows = []
        for tk in close.columns:
            c = close[tk].dropna()
            rows.append(pd.DataFrame({"date": c.index, "ticker": tk, "mom": (c / c.shift(20) - 1).values}))
        m = pd.concat(rows, ignore_index=True).dropna()
        win = pd.Series(np.nan, index=cal)
        for w in wins:
            win[(cal >= w["test_start"]) & (cal <= w["test_end"])] = w["window"]
        m["window"] = m["date"].map(win)
        m = m.dropna(subset=["window"])
        m["window"] = m["window"].astype(int)
        m["seed"] = 0
        mom = m.rename(columns={"mom": "pred"})[["date", "ticker", "pred", "window", "seed"]]
        mom["pred"] = mom["pred"].astype("float64")
        mom.to_parquet(OUT / f"pred_mom_{u}.parquet", index=False)
        rnd = mom.copy()
        rnd["pred"] = np.random.default_rng(0).standard_normal(len(rnd))
        rnd.to_parquet(OUT / f"pred_rnd_{u}.parquet", index=False)
        print(u, "pred 행", len(mom), mom.date.min().date(), mom.date.max().date(), flush=True)


# ------------------------------------------------------------------ 평가
def spearman_by_date(pred_w, y_w):
    """같은 모양의 (날짜×종목) 표 두 개 → 날짜별 스피어먼."""
    m = pred_w.notna() & y_w.notna()
    a = pred_w.where(m).rank(axis=1)
    b = y_w.where(m).rank(axis=1)
    a = a.sub(a.mean(1), axis=0)
    b = b.sub(b.mean(1), axis=0)
    ic = (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    return ic[m.sum(1) >= 3].dropna()


def ic_stats(ic, g):
    yr = ic.groupby(ic.index.year).mean()
    ic5 = ic[ic.index.isin(g)]
    return dict(n_days=int(len(ic)), ic_mean=float(ic.mean()), n_years=int(len(yr)),
                t_year=float(yr.mean() / (yr.std(ddof=1) / np.sqrt(len(yr)))),
                n_grid=int(len(ic5)), ic_mean_grid=float(ic5.mean()),
                t_grid=float(ic5.mean() / (ic5.std(ddof=1) / np.sqrt(len(ic5)))))


def simulate(close, pred_w, g, cost, delay=1, baseline=False, daily_turn=False):
    """일간 순수익률(Series)과 회전율 합계(daily_turn=True 면 일별 회전율 Series). close 는 ffill 전 원본."""
    cal = close.index
    px = close.ffill().to_numpy()
    ret = np.zeros_like(px)
    ret[1:] = px[1:] / px[:-1] - 1
    ret = np.nan_to_num(ret)                      # 상장 전·첫날은 0
    exe = {}                                      # 체결일 위치 → 목표 비중
    P = pred_w.reindex(index=g)
    for t in g:
        s = P.loc[t].dropna()
        if len(s) == 0:
            continue
        i = cal.get_loc(t) + delay
        if i >= len(cal):
            continue
        if baseline:
            pick = s.index
        else:
            k = max(1, int(round(0.1 * len(s))))
            pick = s.sort_values(ascending=False, kind="stable").index[:k]
        w = np.zeros(px.shape[1])
        w[close.columns.get_indexer(pick)] = 1.0 / len(pick)
        exe[i] = w
    first = min(exe)
    w = np.zeros(px.shape[1])
    out, turn, tl = [], 0.0, []
    for i in range(first, len(cal)):
        r = 0.0
        if i > first:
            r = float(w @ ret[i])                 # 전일 종가 비중으로 오늘 수익
            gross = w * (1 + ret[i])
            w = gross / gross.sum() if gross.sum() > 0 else w
        if i in exe:
            tw = exe[i]
            to = float(np.abs(tw - w).sum())
            turn += to
            tl.append((cal[i], to))
            r = (1 + r) * (1 - cost * to) - 1 if i > first else -cost * to
            w = tw
        out.append(r)
    s = pd.Series(out, index=cal[first:])
    if daily_turn:
        ts = pd.Series(0.0, index=s.index)
        for d, to in tl:
            ts[d] = to
        return s, ts
    return s, turn


def perf(s, turn):
    eq = (1 + s).cumprod()
    yrs = len(s) / 252
    return dict(start=str(s.index[0].date()), end=str(s.index[-1].date()), n_days=int(len(s)),
                total=float(eq.iloc[-1] - 1), cagr=float(eq.iloc[-1] ** (1 / yrs) - 1),
                vol=float(s.std(ddof=1) * np.sqrt(252)), sharpe=float(s.mean() / s.std(ddof=1) * np.sqrt(252)),
                mdd=float((eq / eq.cummax() - 1).min()), turnover_total=turn, turnover_annual=turn / yrs)


def evaluate(u, name):
    close = load_panel(u)
    cal = close.index
    wins = windows(cal)
    g = grid(cal, wins)
    y, yr = labels(close)
    pr = pd.read_parquet(OUT / f"pred_{name}_{u}.parquet")
    pw = pr.pivot(index="date", columns="ticker", values="pred").reindex(index=cal, columns=close.columns)
    test_mask = (cal >= wins[0]["test_start"]) & (cal <= wins[-1]["test_end"])
    res = dict(universe=u, signal=name,
               windows=[{k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in w.items()} for w in wins],
               grid=dict(n=int(len(g)), first=str(g[0].date()), last=str(g[-1].date())))
    # 정답 대조(파일 vs 독립 계산)
    lab = pd.read_parquet(DATA / f"label_{u}.parquet")
    lw = lab.pivot(index="date", columns="ticker", values="y5").reindex(index=cal, columns=close.columns)
    lrw = lab.pivot(index="date", columns="ticker", values="y5_rank").reindex(index=cal, columns=close.columns)
    res["label_check"] = dict(y5_max_abs_diff=float(np.nanmax(np.abs(lw.to_numpy() - y.to_numpy()))),
                              y5_nan_mismatch=int((lw.isna() != y.isna()).to_numpy().sum()),
                              rank_max_abs_diff=float(np.nanmax(np.abs(lrw.to_numpy() - yr.to_numpy()))))
    # IC: 구간별(전체·개발·확인), 정답 섞기
    ic = spearman_by_date(pw[test_mask], y[test_mask])
    res["ic"] = {"all": ic_stats(ic, g),
                 "dev": ic_stats(ic[ic.index.year <= 2018], g),
                 "conf": ic_stats(ic[ic.index.year >= 2019], g)}
    rng = np.random.default_rng(0)
    ysh = y[test_mask].copy()
    arr = ysh.to_numpy()
    for i in range(len(arr)):
        ok = np.flatnonzero(~np.isnan(arr[i]))
        arr[i, ok] = arr[i, rng.permutation(ok)]
    ysh[:] = arr
    res["ic_shuffled"] = ic_stats(spearman_by_date(pw[test_mask], ysh), g)
    # 윈도별 IC
    res["ic_by_window"] = {w["window"]: float(ic[(ic.index >= w["test_start"]) & (ic.index <= w["test_end"])].mean())
                           for w in wins}
    # 포트폴리오
    port = {}
    for delay in (1, 2):
        for c in COSTS + (0.0,):
            key = f"d{delay}_c{c}"
            s, tn = simulate(close, pw, g, c, delay)
            b, bt = simulate(close, pw, g, c, delay, baseline=True)
            port[key] = dict(top=perf(s, tn), ew=perf(b, bt))
            if delay == 1 and c == 0.001:
                for part, m in (("dev", s.index.year <= 2018), ("conf", s.index.year >= 2019)):
                    port[f"{key}_{part}"] = dict(top=perf(s[m], np.nan), ew=perf(b[m], np.nan))
    res["portfolio"] = port
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"indep_{name}_{u}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "preds":
        make_preds()
    elif sys.argv[1] == "run":
        for u in ("u1", "u2"):
            for name in ("mom", "rnd"):
                r = evaluate(u, name)
                p = r["portfolio"]["d1_c0.001"]
                print(u, name, "IC", round(r["ic"]["all"]["ic_mean"], 5), "t", round(r["ic"]["all"]["t_year"], 3),
                      "top sharpe", round(p["top"]["sharpe"], 4), "ew sharpe", round(p["ew"]["sharpe"], 4),
                      "label", r["label_check"], flush=True)
