"""Alpha158 특징과 정답(y5) 생성 (작업자 A, 2단계).

출처: microsoft/qlib `qlib/contrib/data/loader.py` 의 `Alpha158DL.get_feature_config` (커밋 8a16503) 와
연산자 정의 `qlib/data/ops.py`, `qlib/data/_libs/rolling.pyx` 를 읽고 numpy 로 옮겼다. qlib 은 설치하지 않는다.

qlib 과 다른 점 (전부 01_데이터품질.md 6절에 적음)
  1. VWAP0 제외 — 일봉에 VWAP 이 없다. 158개 → **157개**.
  2. 창이 다 차야 값을 낸다. qlib 은 min_periods=1 이라 이력이 짧아도 값을 내지만, 여기서는 그 종목의
     행이 창 길이(전일 대비 항목은 +1)만큼 쌓이기 전에는 NaN 이다.
  3. 거래량이 0 인 날의 VMA·VSTD 는 NaN (qlib 은 1e-12 로 나눠 1e12 대의 값이 나온다).
  4. 무한대는 NaN 으로 바꾼다.
  이름은 qlib 이름 앞에 `f_` 를 붙인다(예: f_KMID, f_ROC5).

미래 정보 차단: 모든 특징은 그 종목의 t일 이전 행만 담긴 창에서 계산한다. 누적 방식(더하고 빼는 이동합)을
쓰지 않고 창마다 새로 계산하므로, 뒤쪽 데이터를 지우거나 계산 구간을 나눠도 값이 달라지지 않는다.

정답: y5[t] = close[t+6] / close[t+1] − 1 (그 종목의 행 기준), y5_rank = 같은 날 종목 간 순위를 [−0.5, 0.5] 로.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOWS = (5, 10, 20, 30, 60)
LOOKBACK = 60            # t일 특징에 필요한 그 종목의 이전 행 수 (60일 창 + 전일 대비 1)
EPS = 1e-12
FIELDS = ["open", "high", "low", "close", "volume"]
KEYS = ["date", "ticker"]

_KBAR = ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"]
_PRICE = ["OPEN0", "HIGH0", "LOW0"]                       # qlib 의 VWAP0 은 뺐다
_ROLL = ["ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV", "IMAX", "IMIN",
         "IMXD", "CORR", "CORD", "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD", "VMA", "VSTD", "WVMA", "VSUMP",
         "VSUMN", "VSUMD"]
FEATURE_NAMES = ["f_" + n for n in _KBAR + _PRICE] + [f"f_{n}{d}" for n in _ROLL for d in WINDOWS]
assert len(FEATURE_NAMES) == 157


# ------------------------------------------------------------------ 긴 표 <-> 종목별 배열
def _prep(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel[KEYS + FIELDS].copy()
    p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
    p["ticker"] = p["ticker"].astype(object)
    p = p.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    assert not p.duplicated(KEYS).any(), "(date, ticker) 중복"
    return p


def _groups(p: pd.DataFrame):
    """ticker 로 정렬된 표에서 (시작, 끝) 행 범위를 종목마다 준다."""
    t = p["ticker"].to_numpy()
    cut = np.flatnonzero(np.r_[True, t[1:] != t[:-1], True])
    return list(zip(cut[:-1], cut[1:]))


# ------------------------------------------------------------------ 창 연산 (열 = 시간축 1차원)
def _win(a, d):
    """[n] -> [n-d+1, d] 창 보기(복사 없음). k번째 줄 = a[k .. k+d-1], 결과는 행 k+d-1 의 값이 된다."""
    return sliding_window_view(a, d)


def _pad(x, n):
    """창 연산 결과(길이 n-d+1)를 앞에 NaN 을 채워 길이 n 으로."""
    out = np.full(n, np.nan)
    if len(x):
        out[n - len(x):] = x
    return out


def _roll(a, d, fn):
    n = len(a)
    if n < d:
        return np.full(n, np.nan)
    return _pad(fn(_win(a, d)), n)


def _mean(a, d):
    return _roll(a, d, lambda w: w.mean(1))


def _sum(a, d):
    return _roll(a, d, lambda w: w.sum(1))


def _std(a, d):          # 표본 표준편차(ddof=1), qlib Std 와 같음
    return _roll(a, d, lambda w: w.std(1, ddof=1))


def _ref(a, k):
    out = np.full(len(a), np.nan)
    if len(a) > k:
        out[k:] = a[:-k]
    return out


def _nanmask(w):
    return np.isnan(w).any(1)


def _argext(a, d, kind):
    """IdxMax/IdxMin: 창 안에서 최고(최저)값의 위치(1..d, 같은 값이면 먼저 나온 것)."""
    def fn(w):
        i = (w.argmax(1) if kind == "max" else w.argmin(1)).astype("float64") + 1
        i[_nanmask(w)] = np.nan
        return i
    return _roll(a, d, fn)


def _rank_pct(a, d):
    """Rank: 창 마지막 값의 백분위(평균 순위 / d). pandas rolling.rank(pct=True) 와 같음."""
    def fn(w):
        last = w[:, -1:]
        r = ((w < last).sum(1) + ((w == last).sum(1) + 1) / 2) / d
        r[_nanmask(w)] = np.nan
        return r
    return _roll(a, d, fn)


def _quantile(a, d, q):
    return _roll(a, d, lambda w: np.quantile(w, q, axis=1))


def _regress(a, d):
    """창 안에서 x=1..d 에 대한 선형회귀: (기울기, R², 마지막 점의 잔차)."""
    n = len(a)
    if n < d:
        z = np.full(n, np.nan)
        return z, z.copy(), z.copy()
    w = _win(a, d)
    x = np.arange(1, d + 1, dtype="float64")
    xc = x - x.mean()
    my = w.mean(1)
    yc = w - my[:, None]
    sxy = yc @ xc
    sxx = (xc * xc).sum()
    syy = (yc * yc).sum(1)
    slope = sxy / sxx
    r2 = sxy * sxy / (sxx * syy)
    r2[np.isclose(np.sqrt(syy / (d - 1)), 0, atol=2e-05)] = np.nan      # qlib: 표준편차가 0 에 가까우면 NaN
    resi = w[:, -1] - (my + slope * xc[-1])
    return _pad(slope, n), _pad(r2, n), _pad(resi, n)


def _corr(a, b, d):
    n = len(a)
    if n < d:
        return np.full(n, np.nan)
    wa, wb = _win(a, d), _win(b, d)
    ac = wa - wa.mean(1)[:, None]
    bc = wb - wb.mean(1)[:, None]
    saa, sbb = (ac * ac).sum(1), (bc * bc).sum(1)
    r = (ac * bc).sum(1) / np.sqrt(saa * sbb)
    bad = (np.isclose(np.sqrt(saa / (d - 1)), 0, atol=2e-05) | np.isclose(np.sqrt(sbb / (d - 1)), 0, atol=2e-05))
    r[bad] = np.nan                                                      # qlib Corr 와 같은 규칙
    return _pad(r, n)


# ------------------------------------------------------------------ 한 종목의 Alpha158
def alpha158_one(o, h, l, c, v) -> np.ndarray:
    """한 종목의 OHLCV(시간순 1차원 배열) -> [n, 157] float32. 각 행은 그 행까지의 값만 쓴다."""
    o, h, l, c, v = (np.asarray(x, dtype="float64") for x in (o, h, l, c, v))
    n = len(c)
    F = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        hl = h - l + EPS
        up, dn = np.maximum(o, c), np.minimum(o, c)
        F["KMID"], F["KLEN"], F["KMID2"] = (c - o) / o, (h - l) / o, (c - o) / hl
        F["KUP"], F["KUP2"] = (h - up) / o, (h - up) / hl
        F["KLOW"], F["KLOW2"] = (dn - l) / o, (dn - l) / hl
        F["KSFT"], F["KSFT2"] = (2 * c - h - l) / o, (2 * c - h - l) / hl
        F["OPEN0"], F["HIGH0"], F["LOW0"] = o / c, h / c, l / c

        c1, v1 = _ref(c, 1), _ref(v, 1)
        dc, dv = c - c1, v - v1
        nan1 = np.isnan(c1)
        gt = np.where(nan1, np.nan, (c > c1).astype("float64"))
        lt = np.where(nan1, np.nan, (c < c1).astype("float64"))
        upc, dnc, absc = np.maximum(dc, 0), np.maximum(-dc, 0), np.abs(dc)     # NaN 은 np.maximum 에서 전파됨
        upv, dnv, absv = np.maximum(dv, 0), np.maximum(-dv, 0), np.abs(dv)
        logv = np.log(v + 1)
        ret1 = c / c1
        dlogv = np.log(v / v1 + 1)
        wv = np.abs(ret1 - 1) * v
        vz = np.where(v > 0, v + EPS, np.nan)                                  # 거래량 0 인 날은 NaN (qlib 과 다름)

        for d in WINDOWS:
            F[f"ROC{d}"] = _ref(c, d) / c
            F[f"MA{d}"] = _mean(c, d) / c
            F[f"STD{d}"] = _std(c, d) / c
            slope, r2, resi = _regress(c, d)
            F[f"BETA{d}"], F[f"RSQR{d}"], F[f"RESI{d}"] = slope / c, r2, resi / c
            mx = _roll(h, d, lambda w: w.max(1))
            mn = _roll(l, d, lambda w: w.min(1))
            F[f"MAX{d}"], F[f"MIN{d}"] = mx / c, mn / c
            F[f"QTLU{d}"], F[f"QTLD{d}"] = _quantile(c, d, 0.8) / c, _quantile(c, d, 0.2) / c
            F[f"RANK{d}"] = _rank_pct(c, d)
            F[f"RSV{d}"] = (c - mn) / (mx - mn + EPS)
            imax, imin = _argext(h, d, "max"), _argext(l, d, "min")
            F[f"IMAX{d}"], F[f"IMIN{d}"], F[f"IMXD{d}"] = imax / d, imin / d, (imax - imin) / d
            F[f"CORR{d}"] = _corr(c, logv, d)
            F[f"CORD{d}"] = _corr(ret1, dlogv, d)
            F[f"CNTP{d}"], F[f"CNTN{d}"] = _mean(gt, d), _mean(lt, d)
            F[f"CNTD{d}"] = F[f"CNTP{d}"] - F[f"CNTN{d}"]
            sp, sn, sa = _sum(upc, d), _sum(dnc, d), _sum(absc, d)
            F[f"SUMP{d}"], F[f"SUMN{d}"], F[f"SUMD{d}"] = sp / (sa + EPS), sn / (sa + EPS), (sp - sn) / (sa + EPS)
            F[f"VMA{d}"], F[f"VSTD{d}"] = _mean(v, d) / vz, _std(v, d) / vz
            F[f"WVMA{d}"] = _std(wv, d) / (_mean(wv, d) + EPS)
            sp, sn, sa = _sum(upv, d), _sum(dnv, d), _sum(absv, d)
            F[f"VSUMP{d}"], F[f"VSUMN{d}"], F[f"VSUMD{d}"] = sp / (sa + EPS), sn / (sa + EPS), (sp - sn) / (sa + EPS)

        out = np.empty((n, len(FEATURE_NAMES)), dtype="float32")
        for j, name in enumerate(FEATURE_NAMES):
            out[:, j] = F[name[2:]]
    out[~np.isfinite(out)] = np.nan
    return out


# ------------------------------------------------------------------ 패널 전체
def alpha158(panel: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """패널(긴 형식) -> 특징 표(date, ticker, f_* float32), date·ticker 오름차순.

    start·end 를 주면 그 날짜 범위의 행만 돌려준다. 계산에는 각 행 이전의 LOOKBACK 행만 읽으므로
    범위를 나눠 불러도 결과가 같다(메모리 절약용). 패널의 모든 행이 결과에 한 줄씩 대응한다.
    """
    p = _prep(panel)
    d0 = pd.Timestamp(start) if start is not None else p["date"].min()
    d1 = pd.Timestamp(end) if end is not None else p["date"].max()
    dates = p["date"].to_numpy()
    arr = {k: p[k].to_numpy("float64") for k in FIELDS}
    idx, blocks = [], []
    for a, b in _groups(p):
        dt = dates[a:b]
        i0 = int(np.searchsorted(dt, np.datetime64(d0), "left"))
        i1 = int(np.searchsorted(dt, np.datetime64(d1), "right"))
        if i1 <= i0:
            continue
        s = max(0, i0 - LOOKBACK)                    # 필요한 이전 행까지만 읽는다
        f = alpha158_one(*(arr[k][a + s:a + i1] for k in FIELDS))
        blocks.append(f[i0 - s:])
        idx.append(np.arange(a + i0, a + i1))
    if not blocks:
        return pd.DataFrame(columns=KEYS + FEATURE_NAMES)
    idx = np.concatenate(idx)
    out = pd.DataFrame(np.concatenate(blocks), columns=FEATURE_NAMES)
    out.insert(0, "ticker", p["ticker"].to_numpy()[idx])
    out.insert(0, "date", dates[idx])
    return out.sort_values(KEYS, kind="stable").reset_index(drop=True)


def make_labels(panel: pd.DataFrame) -> pd.DataFrame:
    """정답 표(date, ticker, y5, y5_rank). 패널의 모든 행이 들어가며 만들 수 없는 행(마지막 6행 등)은 NaN.

    y5[t] = close[t+6] / close[t+1] − 1 : t일 종가에 신호 → t+1일 종가 체결 → 5거래일 보유.
    y5_rank = 같은 날 y5 가 있는 종목 사이의 순위를 [−0.5, 0.5] 로 (동점은 평균 순위, 종목이 하나면 0).
    """
    p = _prep(panel)
    c = p["close"].to_numpy("float64")
    y = np.full(len(p), np.nan)
    for a, b in _groups(p):
        if b - a > 6:
            y[a:b - 6] = c[a + 6:b] / c[a + 1:b - 5] - 1
    out = p[KEYS].copy()
    out["y5"] = y
    g = out.groupby("date")["y5"]
    n = g.transform("count")
    out["y5_rank"] = ((g.rank(method="average") - 1) / (n - 1).where(n > 1) - 0.5).where(n > 1, 0.0).where(out["y5"].notna())
    return out.sort_values(KEYS, kind="stable").reset_index(drop=True)


def make_seq(panel: pd.DataFrame, L: int = 60, start=None, end=None):
    """(X[N, L, 6] float32, index[date, ticker]). 시퀀스의 유일한 구현인 `dlsol.seqstore.SeqStore` 를 감싼 것.

    start·end 를 주면 그 날짜 범위의 행만 만든다(전체는 U1 에서 약 1.4GB 이므로 범위를 나눠 쓸 것).
    """
    from .seqstore import SeqStore
    store = SeqStore(panel, L=L)
    df = None
    if start is not None or end is not None:
        d = pd.to_datetime(panel["date"])
        m = pd.Series(True, index=panel.index)
        if start is not None:
            m &= d >= pd.Timestamp(start)
        if end is not None:
            m &= d <= pd.Timestamp(end)
        df = panel.loc[m, KEYS]
    return store.make_seq(df)
