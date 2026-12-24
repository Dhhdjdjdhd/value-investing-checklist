"""패널 구축 (작업자 A, 1단계).

    py -3.12 src/dlsol/panel.py select   # 기존 CSV에서 처음 8년 거래대금으로 U1 후보 선정 -> data/u1_selection.csv
    py -3.12 src/dlsol/panel.py fetch    # 선정 종목 + ETF를 Yahoo에서 새로 받음 -> data/raw/<티커>.csv
    py -3.12 src/dlsol/panel.py build    # data/panel_u1.parquet, data/panel_u2.parquet, data/panel_quality.json
    py -3.12 src/dlsol/panel.py fetch u3 # 연구 22 U3 ETF 37개 -> data/raw/<티커>.csv (실패 기록은 data/raw/_failures_u3.json)
    py -3.12 src/dlsol/panel.py build u3 # data/panel_u3.parquet, data/panel_quality_u3.json (U1·U2 파일은 건드리지 않음)

- 선정에는 SEL_START~SEL_END(처음 8년) 구간의 종가×거래량 중앙값만 쓴다.
- 수집 방식은 `차트 아록리즘 분석/src/data_fetch.py`(Yahoo chart API v8)를 옮긴 것이다.
- 패널 가격은 분할+배당 반영: 배율 = adj_close / close 를 OHLC에 곱한다. 거래량은 Yahoo 값(분할 반영) 그대로.
"""
from __future__ import annotations

import json
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
OLD_PRICES = ROOT.parent / "체크리스트 검증" / "data" / "prices"
OLD_COMPANIES = ROOT.parent / "체크리스트 검증" / "data" / "sec" / "companies.csv"

START = "2000-01-03"          # 패널 시작
SEL_START, SEL_END = "2000-01-01", "2007-12-31"   # 처음 8년 = 첫 학습 구간
N_U1 = 150
MIN_COVER = 0.95              # 선정 구간 거래일의 95% 이상 자료가 있어야 후보
WIN_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}

# U2: 사이먼스식 W3-B의 ETF 30개(섹터 9, 국가 12, 채권·금·리츠 5, 광역 4) + 기준 지수 SPY
ETF_SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
ETF_CTRY = ["EWJ", "EWG", "EWU", "EWZ", "EWY", "EWC", "EWA", "EWH", "EWT", "EWW", "EWS", "FXI"]
ETF_OTHR = ["TLT", "IEF", "LQD", "GLD", "VNQ"]
ETF_BRD = ["EFA", "EEM", "IWM", "QQQ"]
U2 = ETF_SECT + ETF_CTRY + ETF_OTHR + ETF_BRD + ["SPY"]

# U3: 연구 22(22_ETF재시험_설계서.md §2)의 처음 보는 ETF 37개. 기준 지수 SPY는 U2 것을 쓰므로 넣지 않는다.
U3_GROUPS = {
    "국가": ["EWI", "EWP", "EWQ", "EWL", "EWD", "EWN", "EWK", "EWO", "EWM", "EZA", "ILF", "EPP", "EZU"],
    "업종": ["IBB", "IYT", "IYZ", "SMH", "XHB", "XRT", "KBE", "KRE", "XME", "XBI", "ITB", "IGV"],
    "규모스타일": ["MDY", "IJR", "IWF", "IWD", "IWN", "IWO"],
    "자산군": ["SHY", "TIP", "AGG", "SLV", "DBC", "USO"],
}
U3 = [t for g in U3_GROUPS.values() for t in g]

URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
       "?period1=0&period2=9999999999&interval=1d&events=div,split")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-script)"}
COLS = ["open", "high", "low", "close", "volume"]

# 수집처(Yahoo)의 분사 조정 오류로 확인된 날. 전수 조사(01_데이터품질.md 4절)에서 나온 2건만 고친다.
#   "raw"  : 그날 수익률을 원종가(close) 수익률로 바꿈 — 원종가는 연속인데 adj_close만 튄 경우
#   "zero" : 그날 수익률을 0으로 둠 — 원종가·adj_close 모두 분사 가치가 빠져 실제 수익률을 알 수 없는 경우(가정)
FIXES = {
    "DHR": ("2016-07-05", "raw"),    # Fortive 분사. adj_close +61.2%, close +3.6%
    "JCI": ("2007-07-02", "zero"),   # 옛 Tyco International 3사 분할+1:4 병합. close −60.5%, adj_close −53.4%
}


# ---------------------------------------------------------------- 선정
def select() -> pd.DataFrame:
    rows = []
    files = sorted(OLD_PRICES.glob("*.csv"))
    t0 = time.time()
    for i, p in enumerate(files):
        tk = p.stem
        if tk == "splits" or tk.upper() in WIN_RESERVED:
            continue
        try:
            d = pd.read_csv(p, usecols=["date", "close", "volume"])
        except ValueError:
            continue
        first, last = (d["date"].iloc[0], d["date"].iloc[-1]) if len(d) else ("", "")
        d = d[(d["date"] >= SEL_START) & (d["date"] <= SEL_END)].dropna()
        d = d[(d["close"] > 0) & (d["volume"] > 0)]
        dv = d["close"] * d["volume"]
        rows.append((tk, first, last, len(d), float(dv.median()) if len(d) else np.nan))
        if i % 500 == 0:
            print(i, tk, round(time.time() - t0), flush=True)
    s = pd.DataFrame(rows, columns=["ticker", "first", "last", "n_sel", "dv_med"])
    comp = pd.read_csv(OLD_COMPANIES)
    comp["ticker"] = comp["tickers"].fillna("").str.split(";").str[0].str.replace(".", "-", regex=False)
    comp = comp[comp.ticker != ""].drop_duplicates("ticker")
    s = s.merge(comp[["ticker", "name", "sic", "sicDescription", "entityType", "delisted_guess"]], on="ticker", how="left")
    n_ref = s["n_sel"].max()
    s["eligible"] = s["n_sel"] >= MIN_COVER * n_ref
    s["rank"] = s["dv_med"].where(s["eligible"]).rank(ascending=False, method="first")
    s = s.sort_values("rank")
    DATA.mkdir(exist_ok=True)
    s.to_csv(DATA / "u1_selection.csv", index=False, encoding="utf-8-sig")
    print("files", len(s), "ref days", n_ref, "eligible", int(s.eligible.sum()))
    return s


# ---------------------------------------------------------------- 수집
def http_get_json(url: str) -> dict:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if not (e.code == 429 or 500 <= e.code < 600) or attempt == 5:
                raise
            time.sleep(2 ** (attempt + 1) + random.uniform(0, 1))
        except (urllib.error.URLError, TimeoutError):
            if attempt == 5:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def parse_chart(payload: dict):
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"Yahoo error: {chart['error']}")
    res = (chart.get("result") or [None])[0]
    if not res or not res.get("timestamp"):
        raise ValueError("빈 응답")
    off = timedelta(seconds=res["meta"].get("gmtoffset", 0))
    day = lambda ts: (datetime.fromtimestamp(int(ts), tz=timezone.utc) + off).strftime("%Y-%m-%d")
    q = res["indicators"]["quote"][0]
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    df = pd.DataFrame({"date": [day(t) for t in res["timestamp"]], "open": q.get("open"), "high": q.get("high"),
                       "low": q.get("low"), "close": q.get("close"),
                       "adj_close": adj if adj is not None else q.get("close"), "volume": q.get("volume")})
    df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    end = (res["meta"].get("currentTradingPeriod") or {}).get("regular", {}).get("end")
    if len(df) and end and time.time() < end and df["date"].iloc[-1] == day(end):
        df = df.iloc[:-1]                      # 장이 안 끝난 당일 바 제외
    while len(df) and pd.isna(df["close"].iloc[-1]):
        df = df.iloc[:-1]
    ev = res.get("events") or {}
    splits = [(day(v["date"]), v["numerator"], v["denominator"]) for v in (ev.get("splits") or {}).values()]
    return df, sorted(splits)


def fetch(tickers: list[str], force: bool = False, fail_name: str = "_failures.json") -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    fail = {}
    sp_path = RAW / "_splits.csv"
    sp_rows = pd.read_csv(sp_path).values.tolist() if sp_path.exists() else []
    for i, t in enumerate(tickers, 1):
        out = RAW / f"{t}.csv"
        if out.exists() and not force:
            continue
        try:
            df, sp = parse_chart(http_get_json(URL.format(ticker=t)))
            df.to_csv(out, index=False)
            sp_rows = [r for r in sp_rows if r[0] != t] + [[t, *s] for s in sp]
            print(f"[{i}/{len(tickers)}] {t}: {len(df)}행 {df['date'].iloc[0]} ~ {df['date'].iloc[-1]}", flush=True)
        except Exception as e:  # noqa: BLE001
            fail[t] = f"{type(e).__name__}: {e}"
            print(f"[{i}/{len(tickers)}] {t}: 실패 {fail[t]}", flush=True)
        time.sleep(random.uniform(1.0, 2.0))
    pd.DataFrame(sp_rows, columns=["ticker", "date", "numerator", "denominator"]).to_csv(sp_path, index=False)
    (RAW / fail_name).write_text(json.dumps(fail, ensure_ascii=False, indent=1), encoding="utf-8")
    return fail


# ---------------------------------------------------------------- 패널
def load_adjusted(ticker: str, cal: pd.DatetimeIndex | None, q: dict) -> pd.DataFrame:
    """원시 CSV -> 수정주가 OHLCV(긴 형식 한 종목). 정리 내용은 q에 센다."""
    d = pd.read_csv(RAW / f"{ticker}.csv", parse_dates=["date"])
    d = d[d["date"] >= START].drop_duplicates("date", keep="last").sort_values("date")
    n0 = len(d)
    bad_c = ~((d["close"] > 0) & (d["adj_close"] > 0))
    d = d[~bad_c]
    if cal is not None:
        off = ~d["date"].isin(cal)
        q["off_calendar"] = int(off.sum())
        d = d[~off]
    f = d["adj_close"] / d["close"]
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    bad_ohl = ~((o > 0) & (h > 0) & (l > 0))           # 시·고·저 결측/0 -> 종가로 채움(하루 폭 0으로 취급)
    o, h, l = o.where(~bad_ohl, c), h.where(~bad_ohl, c), l.where(~bad_ohl, c)
    hi, lo = np.maximum.reduce([o, h, l, c]), np.minimum.reduce([o, h, l, c])
    logic = (h < hi * (1 - 1e-6)) | (l > lo * (1 + 1e-6))  # 고가<시·종가 또는 저가>시·종가 -> 고저를 넓혀 바로잡음
    vol = d["volume"].astype("float64")
    if ticker in FIXES:                                   # 수집처 조정 오류 보정: 그날 이전 배율을 통째로 고침
        day, mode = FIXES[ticker]
        i = int(np.flatnonzero(d["date"].values == np.datetime64(day))[0])
        ac = (c * f).values
        target = c.values[i] / c.values[i - 1] if mode == "raw" else 1.0
        f = f.copy()
        f.iloc[:i] *= ac[i] / (ac[i - 1] * target)
        q["manual_fix"] = f"{day} {mode}: 수정 종가 수익률 {ac[i] / ac[i - 1] - 1:+.3f} -> {target - 1:+.3f}"
    out = pd.DataFrame({"date": d["date"].values.astype("datetime64[ns]"), "ticker": ticker, "open": (o * f).values, "high": (hi * f).values,
                        "low": (lo * f).values, "close": (c * f).values, "volume": vol.fillna(0.0).values})
    r = out["close"].pct_change()
    rr = (c / c.shift(1) - 1).values                      # 배당 미반영 종가 수익률
    q.update(rows=len(out), start=str(out["date"].iloc[0].date()), end=str(out["date"].iloc[-1].date()),
             dropped_bad_close=int(n0 - (~bad_c).sum()), filled_ohl=int(bad_ohl.sum()), fixed_logic=int(logic.sum()),
             zero_vol=int((out["volume"] <= 0).sum()), nan_vol=int(vol.isna().sum()),
             big_moves=[(str(dt.date()), round(float(x), 3)) for dt, x in zip(out["date"][r.abs() > 0.4], r[r.abs() > 0.4])],
             max_abs_ret=float(r.abs().max()), div_factor_first=float(f.iloc[0]),
             max_gap_days=int(out["date"].diff().dt.days.max()),
             flat_days=int(((out["high"] == out["low"]) & (out["volume"] > 0)).sum()),
             n_raw_big=int((np.abs(rr) > 0.4).sum()))
    return out


def build(universes=("u1", "u2"), quality_name="panel_quality.json"):
    q_all = {}
    spy = pd.read_csv(RAW / "SPY.csv", parse_dates=["date"])
    cal = pd.DatetimeIndex(spy.loc[(spy["date"] >= START) & (spy["close"] > 0), "date"])
    lists = {"u2": U2, "u3": U3}
    if "u1" in universes:
        lists["u1"] = pd.read_csv(DATA / "u1_final.csv")["ticker"].tolist()
    for name, tickers in ((u, lists[u]) for u in universes):
        parts = []
        for t in tickers:
            if not (RAW / f"{t}.csv").exists():
                q_all[t] = {"universe": name, "missing_file": True}
                continue
            q = {"universe": name}
            parts.append(load_adjusted(t, cal, q))
            q["missing_in_life"] = int(((cal >= q["start"]) & (cal <= q["end"])).sum() - q["rows"])
            q_all[t] = q
        p = pd.concat(parts, ignore_index=True)
        p["ticker"] = p["ticker"].astype(str)
        p = p.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
        assert not p.duplicated(["date", "ticker"]).any()
        assert p[COLS[:4]].notna().all().all() and (p[COLS[:4]] > 0).all().all()
        p[COLS] = p[COLS].astype("float64")
        p.to_parquet(DATA / f"panel_{name}.parquet", index=False)
        print(name, "rows", len(p), "tickers", p.ticker.nunique(), p.date.min().date(), p.date.max().date(), flush=True)
    (DATA / quality_name).write_text(json.dumps(
        {"calendar_days": len(cal), "calendar_start": str(cal[0].date()), "calendar_end": str(cal[-1].date()),
         "tickers": q_all}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "select":
        select()
    elif cmd == "fetch" and "u3" in sys.argv[2:]:
        print("실패:", fetch(U3, force="--force" in sys.argv, fail_name="_failures_u3.json"))
    elif cmd == "fetch":
        sel = pd.read_csv(DATA / "u1_final.csv")["ticker"].tolist()
        print("실패:", fetch(U2 + sel, force="--force" in sys.argv))
    elif cmd == "build" and "u3" in sys.argv[2:]:
        build(("u3",), "panel_quality_u3.json")
    elif cmd == "build":
        build()
