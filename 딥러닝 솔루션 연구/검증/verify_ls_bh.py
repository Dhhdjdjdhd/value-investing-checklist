"""long_short·buy_hold·동일비중 기준선 독립 대조 (작업자 A, 3차). 합성 자료만 쓴다(실제 preds 읽지 않음).

    py -3.12 검증/verify_ls_bh.py      # → data/verify/ls_bh_check.json

독립 구현은 비중이 아니라 종목별 '금액'을 들고 가는 방식으로 새로 짰다(verify_engine.simulate 도 쓰지 않음).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from dlsol.backtest import backtest_preds, buy_hold, long_short  # noqa: E402

OUT = HERE.parent / "data" / "verify"
FRAC, HOLD = 0.10, 5


def synth(seed=0, T=160, N=37):
    """합성 패널·예측: 중간 결측 가격, 늦게 상장·일찍 상폐, 동점 점수, 점수 없는 종목 포함."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2020-01-01", periods=T)
    names = [f"S{i:02d}" for i in range(N)]
    px = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, (T, N)), 0))
    c = pd.DataFrame(px, cal, names)
    c.iloc[:30, 3] = np.nan                       # 늦게 상장
    c.iloc[120:, 5] = np.nan                      # 상폐(이후 가격 없음)
    for j in (7, 8, 9):                           # 중간 결측(거래 정지)
        c.iloc[rng.choice(np.arange(20, T - 10), 6, replace=False), j] = np.nan
    panel = c.stack().rename("close").reset_index()
    panel.columns = ["date", "ticker", "close"]
    rows = []
    for d in cal[:-3]:
        for n in names:
            if np.isnan(c.at[d, n]) or (n == "S11" and d.day % 3 == 0):   # 가격 없는 날·가끔 점수 없음
                continue
            v = float(rng.integers(0, 6)) if n in ("S20", "S21", "S22", "S23") else float(rng.standard_normal())
            rows.append((d, n, v))
    preds = pd.DataFrame(rows, columns=["date", "ticker", "pred"]).assign(window=0, seed=0)
    return c, panel, preds


def ind_book(c, preds, side, delay=1):
    """독립: 종목별 금액 장부. 반환 (gross 일간, 회전율 일별), 색인 = 첫 신호일 ~ 마지막 신호+delay+5."""
    cal = list(c.index)
    pxf = c.ffill()
    pdates = sorted(preds["date"].unique())
    sig = pdates[::HOLD]
    start = cal.index(sig[0])
    end = min(len(cal) - 1, cal.index(sig[-1]) + delay + HOLD)
    tgt = {}
    for d in sig:
        e = cal.index(d) + delay
        if e > end:
            continue
        s = preds[preds["date"] == d][["ticker", "pred"]].dropna()
        if side == "all":
            pick = list(s["ticker"])
        else:
            k = max(1, int(round(FRAC * len(s))))
            key = (lambda r: (-r.pred, r.ticker)) if side == "top" else (lambda r: (r.pred, r.ticker))
            pick = [r.ticker for r in sorted(s.itertuples(), key=key)[:k]]
        tgt[e] = pick
    book = {}                                     # 종목 → 금액(총자산 1 에서 시작, 비용 전)
    gross, turn = [], []
    for i in range(start, end + 1):
        tot0 = sum(book.values())
        if i > start and tot0 > 0:
            for n in book:
                p0, p1 = pxf.iat[i - 1, c.columns.get_loc(n)], pxf.iat[i, c.columns.get_loc(n)]
                book[n] *= (p1 / p0) if (p0 == p0 and p1 == p1) else 1.0
            g = sum(book.values()) / tot0 - 1
        else:
            g = 0.0
        to = 0.0
        if i in tgt:
            tot = sum(book.values()) or 1.0
            cur = {n: v / tot for n, v in book.items()}
            new = {n: 1.0 / len(tgt[i]) for n in tgt[i]}
            to = sum(abs(new.get(n, 0) - cur.get(n, 0)) for n in set(cur) | set(new))
            book = {n: w * tot for n, w in new.items()}
        gross.append(g)
        turn.append(to)
    idx = c.index[start:end + 1]
    return pd.Series(gross, idx), pd.Series(turn, idx)


def ind_long_short(c, preds, cost):
    gt, tt = ind_book(c, preds, "top")
    gb, tb = ind_book(c, preds, "bottom")
    return (gt - gb) - cost * (tt + tb), gt - gb, tt + tb


def ind_buy_hold(spy, index, cost, delay=1):
    """독립: 신호 첫날부터 delay 일 뒤 종가에 사서 보유. 각 날 수익 = 그날까지 마지막 가격 / 전일까지 마지막 가격 − 1."""
    s = spy.dropna().sort_index()
    asof = s.reindex(s.index.union(index)).ffill().reindex(index)
    r = (asof / asof.shift(1) - 1).fillna(0.0).to_numpy()
    r[: delay + 1] = 0.0
    r[delay] = -cost
    return pd.Series(r, index)


def mx(a, b):
    a, b = a.align(b)
    return float((a - b).abs().max()) if a.notna().all() and b.notna().all() else float("nan")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}
    for seed in (0, 1, 2):
        c, panel, preds = synth(seed)
        r = {}
        for cost in (0.0, 0.001, 0.002):
            e = long_short(preds, panel, cost=cost)
            n, g, t = ind_long_short(c, preds, cost)
            r[f"ls_c{cost}"] = dict(net=mx(e.net, n), gross=mx(e.gross, g), turn=mx(e.turnover, t),
                                    n_days=[len(e.net), len(n)])
        for side in ("top", "bottom", "all"):
            for delay in (1, 2):
                e = backtest_preds(preds, panel, cost=0.001, side=side, delay=delay)
                g, t = ind_book(c, preds, side, delay)
                r[f"{side}_d{delay}"] = dict(gross=mx(e.gross, g), turn=mx(e.turnover, t))
        # buy_hold: SPY 대용으로 S07(중간 결측 있음)·S00(결측 없음), 색인 = 동일비중 기준선 색인
        idx = backtest_preds(preds, panel, cost=0.001, side="all").net.index
        for nm in ("S00", "S07"):
            for delay in (1, 2):
                spy = c[nm]
                r[f"bh_{nm}_d{delay}"] = mx(buy_hold(spy, idx, 0.001, delay), ind_buy_hold(spy, idx, 0.001, delay))
        # 색인에 없는 날짜가 SPY 에만 있을 때(엔진 가정 밖): 색인에서 하루 빼고 비교
        idx2 = idx.delete(10)
        r["bh_extra_spy_day"] = mx(buy_hold(c["S00"], idx2, 0.001), ind_buy_hold(c["S00"], idx2, 0.001))
        res[f"seed{seed}"] = r
        print(seed, json.dumps(r, ensure_ascii=False), flush=True)
    # 동점 집중: 점수 3단계뿐 → 동점이 상위 칸(k=4)보다 훨씬 많음
    for seed in (0, 1):
        c, panel, preds = synth(seed)
        preds = preds.assign(pred=np.random.default_rng(seed + 10).integers(0, 3, len(preds)).astype(float))
        e = long_short(preds, panel, cost=0.001)
        n, g, t = ind_long_short(c, preds, 0.001)
        r = dict(ls_net=mx(e.net, n), ls_turn=mx(e.turnover, t))
        for side in ("top", "bottom"):
            r[side] = mx(backtest_preds(preds, panel, cost=0.001, side=side).gross, ind_book(c, preds, side)[0])
        res[f"ties_seed{seed}"] = r
        print("동점", seed, r, flush=True)
    # 실제 자료의 전제 확인(가격만, preds 아님): SPY 가 U1·U2 달력의 모든 날에 가격이 있는가
    root = HERE.parent / "data"
    p2 = pd.read_parquet(root / "panel_u2.parquet", columns=["date", "ticker", "close"])
    p1 = pd.read_parquet(root / "panel_u1.parquet", columns=["date"])
    spy = p2[p2.ticker == "SPY"].set_index("date")["close"]
    cal1, cal2 = pd.DatetimeIndex(p1["date"].unique()), pd.DatetimeIndex(p2["date"].unique())
    res["real_calendar"] = dict(n_cal_u1=len(cal1), n_cal_u2=len(cal2), same_cal=bool(cal1.sort_values().equals(cal2.sort_values())),
                                spy_days=int(spy.notna().sum()), spy_missing_on_cal=int(len(cal2.difference(spy.dropna().index))),
                                spy_extra_days=int(len(spy.dropna().index.difference(cal2))))
    print(res["real_calendar"], flush=True)
    (OUT / "ls_bh_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
