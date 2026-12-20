"""원시 OHLCV 60일 창을 배치 단위로 잘라 주는 저장소 (시퀀스 입력의 유일한 구현, 매니저 확정).

전체를 [N, 60, 6] 으로 한 번에 만들면 U1 에서 약 1.4GB 라서, 하루 단위 채널만 들고 있다가
필요한 행의 창만 그때그때 만든다.

채널 6개 (t일까지의 가격만 사용, 창 안에서 정규화)
  0 r = log(종가/전일 종가) / 0.02
  1 h = log(고가/종가) / 0.02      2 l = log(저가/종가) / 0.02      3 o = log(시가/종가) / 0.02
  4 v = log1p(거래량) − 창 평균     (거래량 0 은 평균으로 채워 0)
  5 p = log(종가 / 창 마지막 종가) / 0.1
  전부 ±10 으로 자른다.

창은 종목의 "행" 기준 60개다(그 종목에 빠진 날짜가 있으면 건너뛴다). 종가가 없거나 0 이하인 행은 버린다.
종목의 59번째 행 이전(이력이 모자란 행)은 locate 가 −1 을 준다.

출처: 3차 연구 `차트 아록리즘 분석/src/lab_seq.py` 의 channels·SeqData.gather 를 옮겨 쓰고,
종목별 반복을 없애려고 모든 종목을 한 배열에 이어 붙였다.
"""
import warnings

import numpy as np
import pandas as pd

L = 60
N_CH = 6


class SeqStore:
    def __init__(self, panel, L=L):
        self.L = L
        p = panel[["date", "ticker", "open", "high", "low", "close", "volume"]]
        p = p[p["close"] > 0].sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
        tick = p["ticker"].to_numpy(dtype=object)
        new = np.r_[True, tick[1:] != tick[:-1]]
        first = np.flatnonzero(new)
        self.pos = (np.arange(len(p)) - first[np.cumsum(new) - 1]).astype(np.int32)  # 종목 안에서 몇 번째 행
        o, h, l, c, v = (p[k].to_numpy("float64") for k in ("open", "high", "low", "close", "volume"))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.zeros(len(p))
            r[1:] = np.log(c[1:] / c[:-1])
            r[new] = 0.0   # 종목 첫 행은 전일 종가가 없다(창에는 들어가지 않는 행이다: 창 첫 행은 pos>=0, r 은 pos>=1 에서만 뜻이 있음)
            lv = np.where(v > 0, np.log1p(v), np.nan)
            self.ch = np.stack([r / 0.02, np.log(h / c) / 0.02, np.log(l / c) / 0.02, np.log(o / c) / 0.02, lv], 1).astype("float32")
        self.lc = np.log(c)
        self.lookup = pd.DataFrame({"date": pd.to_datetime(p["date"]).astype("datetime64[ns]").to_numpy(),
                                    "ticker": tick, "g": np.arange(len(p), dtype=np.int64)})
        self.off = np.arange(-L + 1, 1)

    def locate(self, df):
        """df(date, ticker) -> 행 번호 배열. 저장소에 없거나 이력이 L 행 미만이면 −1."""
        k = pd.DataFrame({"date": pd.to_datetime(df["date"]).astype("datetime64[ns]").to_numpy(),
                          "ticker": df["ticker"].to_numpy(dtype=object)})
        g = k.merge(self.lookup, on=["date", "ticker"], how="left")["g"].to_numpy("float64")
        g = np.where(np.isnan(g), -1, g).astype(np.int64)
        g[(g >= 0) & (self.pos[np.maximum(g, 0)] < self.L - 1)] = -1
        return g

    def gather(self, g):
        """행 번호(모두 >= 0) -> [n, L, 6] float32. 창 = 그 종목의 행 g−L+1 .. g (t일 포함, 이후 없음)."""
        g = np.asarray(g, dtype=np.int64)
        assert (g >= 0).all() and (self.pos[g] >= self.L - 1).all(), "이력이 모자란 행"
        idx = g[:, None] + self.off
        out = np.empty((len(g), self.L, N_CH), dtype="float32")
        x = self.ch[idx]
        # r 은 창 첫 행에서도 그 전날 종가를 쓴다. 종목의 0번째 행이 창 첫 행이면 전날이 없으므로 0.
        lv = x[:, :, 4]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(lv, axis=1, keepdims=True)
        x[:, :, 4] = lv - mu
        out[:, :, :5] = x
        p = self.lc[idx]
        out[:, :, 5] = (p - p[:, -1:]) / 0.1
        np.nan_to_num(out, copy=False, nan=0.0, posinf=10.0, neginf=-10.0)
        return np.clip(out, -10, 10, out=out)

    def make_seq(self, df=None):
        """(X[N, L, 6], index DataFrame[date, ticker]). df 가 없으면 이력이 충분한 모든 행(큰 유니버스에서는 메모리 주의)."""
        if df is None:
            g = np.flatnonzero(self.pos >= self.L - 1)
        else:
            g = self.locate(df)
            g = g[g >= 0]
        idx = self.lookup.iloc[g][["date", "ticker"]].reset_index(drop=True)
        return self.gather(g), idx
