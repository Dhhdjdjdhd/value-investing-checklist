"""연구 22 evaluate_config 독립 대조 (작업자 A, 4차). 합성 자료만 쓴다(실제 preds 읽지 않음).

    py -3.12 검증/verify_eval22.py      # → data/verify/eval22_check.json

독립 구현:
- 씨앗 합치기: (씨앗, 날짜)별 정수 순위 합 / (n × 씨앗 수) — 부동소수 합산 순서와 무관한 정확한 동점
- IC: scipy spearmanr, 종목 5개 미만·한쪽 상수인 날 제외. 묶음 IC 는 묶음 안 종목만
- 백테스트: 종목별 금액 장부(verify_ls_bh.ind_book 을 frac·hold·비용 인자로 넓힘)
- t: 교과서 CR1 연도 군집 t, ic[::5] 단순 t. DSR: verify_stats.dsr. 부트스트랩: verify_boot_rng 의 엔진 배치 모양 구현
"""
import json
import sys
from fractions import Fraction
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from verify_boot_rng import boot_prob_englayout  # noqa: E402
from verify_ls_bh import ind_buy_hold  # noqa: E402
from verify_stats import dsr  # noqa: E402
from dlsol.evaluate import evaluate_config  # noqa: E402

OUT = HERE.parent / "data" / "verify"
GROUPS = {   # 설계서 §2 명단(엔진 상수를 읽지 않고 다시 적음)
    "국가": ["EWI", "EWP", "EWQ", "EWL", "EWD", "EWN", "EWK", "EWO", "EWM", "EZA", "ILF", "EPP", "EZU"],
    "업종": ["IBB", "IYT", "IYZ", "SMH", "XHB", "XRT", "KBE", "KRE", "XME", "XBI", "ITB", "IGV"],
    "규모스타일": ["MDY", "IJR", "IWF", "IWD", "IWN", "IWO"],
    "자산군": ["SHY", "TIP", "AGG", "SLV", "DBC", "USO"],
}
CFG = {"T30-5": (0.3, 5), "T30-20": (0.3, 20)}
COSTS = (0.0005, 0.0010, 0.0020)
DEV_LAST = 2018


# ------------------------------------------------------------------ 합성 자료
def synth(seed, n_seeds):
    """2015~2021 일봉, U3 37개 이름. 늦은 상장(자산군 일부), 중간 결측, 동점 유도 씨앗 예측."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2015-01-01", "2021-12-31")
    names = [t for g in GROUPS.values() for t in g]
    T, N = len(cal), len(names)
    c = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, (T, N)), 0)), cal, names)
    c.iloc[:400, names.index("SLV")] = np.nan          # 늦은 상장 → 초기에 자산군 5종목(묶음 IC 5 미만 제외 검사)
    c.iloc[:400, names.index("USO")] = np.nan
    c.iloc[:200, names.index("DBC")] = np.nan          # 처음 200일은 자산군 4종목
    for j in (3, 15, 30):
        c.iloc[rng.choice(np.arange(50, T - 50), 8, replace=False), j] = np.nan
    panel = c.stack().rename("close").reset_index()
    panel.columns = ["date", "ticker", "close"]
    for k in ("open", "high", "low"):
        panel[k] = panel["close"]
    panel["volume"] = 1e6
    panel = panel[["date", "ticker", "open", "high", "low", "close", "volume"]]
    w = c.ffill()
    y5 = (w.shift(-6) / w.shift(-1) - 1).where(c.notna())
    label = y5.stack().rename("y5").reset_index()
    label.columns = ["date", "ticker", "y5"]
    rows = []
    pdays = cal[60:-10]
    base = rng.standard_normal((len(pdays), N))
    for s in range(n_seeds):
        x = base + rng.standard_normal(base.shape) * 0.7
        for i, d in enumerate(pdays):
            v = x[i].copy()
            if n_seeds > 1 and i % 3 == 0:             # 동점 유도: 씨앗 0 그대로, 1 은 쌍을 맞바꿈, 2 는 쌍을 같은 값 → 두 종목 순위 합이 같음
                v = base[i].copy()
                for a, b in ((0, 1), (13, 14), (25, 26)):
                    if s == 1:
                        v[a], v[b] = v[b], v[a]
                    elif s == 2:
                        v[b] = v[a]
            for j, t in enumerate(names):
                if pd.notna(c.at[d, t]) and not (t == "KBE" and i % 7 == 0):
                    rows.append((d, t, float(v[j]), i // 250, s))
    preds = pd.DataFrame(rows, columns=["date", "ticker", "pred", "window", "seed"])
    spy = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, T))), cal)
    return c, panel, label, preds, spy


# ------------------------------------------------------------------ 독립 구현
def ind_combine(preds):
    S = preds["seed"].nunique()
    if S == 1:
        return preds[["date", "ticker", "pred"]].copy()
    out = []
    for d, g in preds.groupby("date"):
        rs = {}
        for _, h in g.groupby("seed"):
            r = rankdata(h["pred"].to_numpy(), method="average")       # 1..n (동점 평균)
            n = len(h)
            for t, x in zip(h["ticker"], r):
                rs.setdefault(t, []).append((x, n))
        for t, v in rs.items():
            out.append((d, t, float(sum(Fraction(x) / n for x, n in v) / len(v))))   # 분수로 정확히
    return pd.DataFrame(out, columns=["date", "ticker", "pred"])


def ind_ic(df, min_n=5):
    out = {}
    for d, g in df.dropna(subset=["pred", "y5"]).groupby("date"):
        if len(g) < min_n or g["pred"].nunique() < 2 or g["y5"].nunique() < 2:
            continue
        out[d] = spearmanr(g["pred"], g["y5"])[0]
    return pd.Series(out, dtype="float64").sort_index()


def t_cluster(ic):
    x = ic.to_numpy()
    if len(x) < 3:
        return np.nan
    e = x - x.mean()
    s = pd.Series(e).groupby(ic.index.year.to_numpy()).sum().to_numpy()
    G = len(s)
    if G < 2:
        return np.nan
    return float(x.mean() / sqrt(G / (G - 1) * (s ** 2).sum() / len(x) ** 2))


def t_simple(ic, step=5):
    x = ic.to_numpy()[::step]
    return float(x.mean() / x.std(ddof=1) * sqrt(len(x))) if len(x) > 2 else np.nan


def ic_row(i):
    return dict(ic_days=len(i), IC=float(i.mean()) if len(i) else np.nan, IC_t_cluster=t_cluster(i),
                IC_t_nonoverlap=t_simple(i), IC_pos_rate=float((i > 0).mean()) if len(i) else np.nan)


def book(c, p, side, frac, hold, cost, delay=1):
    """종목별 금액 장부. -> (net, turnover, n_held{체결일: 종목 수}), 색인 = 첫 신호일 ~ 마지막 신호 + delay + hold."""
    cal = list(c.index)
    pxf = c.ffill()
    pdates = sorted(p["date"].unique())
    sig = pdates[::hold]
    start = cal.index(sig[0])
    end = min(len(cal) - 1, cal.index(sig[-1]) + delay + hold)
    tgt = {}
    for d in sig:
        e = cal.index(d) + delay
        if e > end:
            continue
        s = p[p["date"] == d]
        if side == "all":
            pick = list(s["ticker"])
        else:
            k = max(1, int(round(frac * len(s))))
            pick = [r.ticker for r in sorted(s.itertuples(), key=lambda r: (-r.pred, r.ticker))[:k]]
        tgt[e] = pick
    bk, net, turn, held = {}, [], [], {}
    for i in range(start, end + 1):
        tot0 = sum(bk.values())
        if i > start and tot0 > 0:
            for n in bk:
                j = c.columns.get_loc(n)
                p0, p1 = pxf.iat[i - 1, j], pxf.iat[i, j]
                bk[n] *= (p1 / p0) if (p0 == p0 and p1 == p1) else 1.0
            g = sum(bk.values()) / tot0 - 1
        else:
            g = 0.0
        to = 0.0
        if i in tgt:
            tot = sum(bk.values()) or 1.0
            cur = {n: v / tot for n, v in bk.items()}
            new = {n: 1.0 / len(tgt[i]) for n in tgt[i]}
            to = sum(abs(new.get(n, 0) - cur.get(n, 0)) for n in set(cur) | set(new))
            bk = {n: w * tot for n, w in new.items()}
            held[cal[i]] = len(tgt[i])
            g = (1 + g) * (1 - cost * to) - 1
        net.append(g)
        turn.append(to)
    idx = c.index[start:end + 1]
    return pd.Series(net, idx), pd.Series(turn, idx), pd.Series(held, dtype="float64")


def ph(s, phase):
    y = s.index.year
    return s if phase == "all" else (s[y <= DEV_LAST] if phase == "dev" else s[y > DEV_LAST])


def perf(r):
    r = np.asarray(r, float)
    eq = np.cumprod(1 + r)
    peak = np.maximum(np.maximum.accumulate(eq), 1.0)
    sd = r.std(ddof=1)
    return dict(CAGR=float(eq[-1] ** (252 / len(r)) - 1), vol=float(sd * sqrt(252)),
                Sharpe=float(r.mean() / sd * sqrt(252)), MDD=float((eq / peak - 1).min()), days=len(r))


def ind_eval(c, label, preds, spy):
    p = ind_combine(preds)
    j = p.merge(label, on=["date", "ticker"], how="left")
    ic = ind_ic(j)
    gmap = {t: k for k, v in GROUPS.items() for t in v}
    gic = {k: ind_ic(j[j["ticker"].map(gmap) == k]) for k in GROUPS}
    n_names = p.groupby("date").size()
    rows = []
    for name, (frac, hold) in CFG.items():
        bt = {cst: book(c, p, "top", frac, hold, cst) for cst in COSTS}
        dl = book(c, p, "top", frac, hold, 0.001, delay=2)[0]
        ew, ewt, _ = book(c, p, "all", frac, hold, 0.001)
        sp = ind_buy_hold(spy, ew.index, 0.001)
        for phase in ("all", "dev", "confirm"):
            row = dict(config=name, frac=frac, hold=hold, phase=phase, **ic_row(ph(ic, phase)))
            for cst, (n_, t_, h_) in bt.items():
                s = perf(ph(n_, phase))
                k = f"{cst * 100:.2f}%"
                row[f"CAGR_{k}"], row[f"Sharpe_{k}"] = s["CAGR"], s["Sharpe"]
                if cst == 0.001:
                    row.update(vol=s["vol"], MDD=s["MDD"], days=s["days"],
                               turnover_yr=float(ph(t_, phase).sum() / s["days"] * 252))
            net, base = ph(bt[0.001][0], phase), ph(ew, phase)
            row["Sharpe_delay2"] = perf(ph(dl, phase))["Sharpe"]
            e = perf(base)
            row.update(EW_CAGR=e["CAGR"], EW_Sharpe=e["Sharpe"], EW_MDD=e["MDD"],
                       EW_turnover_yr=float(ph(ewt, phase).sum() / e["days"] * 252))
            row["P_sharpe_gt_EW"] = boot_prob_englayout(net.to_numpy(), base.to_numpy())
            row["sharpe_diff_EW"] = perf(net)["Sharpe"] - e["Sharpe"]
            s2 = perf(ph(sp, phase))
            row.update(SPY_CAGR=s2["CAGR"], SPY_Sharpe=s2["Sharpe"], SPY_MDD=s2["MDD"],
                       P_sharpe_gt_SPY=boot_prob_englayout(net.to_numpy(), ph(sp, phase).to_numpy()))
            h = ph(bt[0.001][2], phase)
            row.update(n_tickers_median=float(ph(n_names, phase).median()), n_held_median=float(h.median()),
                       rebalances=len(h), deflated_sharpe=dsr(net.to_numpy(), 12), n_trials=12)
            rows.append(row)
    grows = [dict(group=k, phase=phase, n_tickers_max=len(GROUPS[k]), **ic_row(ph(x, phase)))
             for k, x in gic.items() for phase in ("all", "dev", "confirm")]
    yearly = ic.groupby(ic.index.year).mean()
    return pd.DataFrame(rows), yearly, pd.DataFrame(grows), p, gic


def cmp(a, b, keys):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    out = {}
    for col in a.columns:
        if col in keys:
            assert (a[col].astype(str) == b[col].astype(str)).all(), col
            continue
        x, y = a[col].astype(float).to_numpy(), b[col].astype(float).to_numpy()
        both_nan = np.isnan(x) & np.isnan(y)
        d = np.where(both_nan, 0.0, np.abs(x - y))
        out[col] = float(np.nanmax(np.where(np.isnan(d), np.inf, d)))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}
    for seed, n_seeds in ((0, 3), (1, 3), (2, 1)):
        c, panel, label, preds, spy = synth(seed, n_seeds)
        es, ey, eg = evaluate_config(preds, label, panel, spy_close=spy)
        isum, iy, ig, ip, gic = ind_eval(c, label, preds, spy)
        assert list(es.columns) == list(isum.columns), (set(es.columns) ^ set(isum.columns))
        r = dict(n_seeds=n_seeds, summary=cmp(es, isum, {"config", "phase"}),
                 yearly_max=float((ey["IC"] - iy).abs().max()), yearly_n=[len(ey), len(iy)],
                 group=cmp(eg, ig, {"group", "phase"}))
        # 동점: 엔진 씨앗 합치기 뒤 같은 날 같은 값인 쌍 수 = 독립(정확 분수) 동점 쌍 수
        from dlsol.preds import combine_seeds
        ep = combine_seeds(preds)
        if n_seeds > 1:
            ep["pred"] = ep["pred"].round(12)
            raw = combine_seeds(preds)

            def ties(df):
                return int(sum(len(g) - g["pred"].nunique() for _, g in df.groupby("date")))
            r["ties_engine_rounded"], r["ties_engine_unrounded"], r["ties_indep_exact"] = ties(ep), ties(raw), ties(ip)
        r["asset_group_ic_days_vs_all"] = [int(len(gic["자산군"])), int(len(ind_ic(ip.merge(label, on=["date", "ticker"]))))]
        worst = max(list(r["summary"].values()) + list(r["group"].values()) + [r["yearly_max"]])
        r["worst"] = worst
        res[f"seed{seed}"] = r
        print(seed, n_seeds, "최대차", worst, {k: v for k, v in r.items() if k.startswith(("ties", "asset", "yearly"))}, flush=True)
        big = {k: v for k, v in {**r["summary"], **{"g_" + k: v for k, v in r["group"].items()}}.items() if v > 1e-9}
        if big:
            print("  1e-9 넘는 항목:", big, flush=True)
    (OUT / "eval22_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
