"""합성 데이터 생성기 — 설계서 3절 파일 규약과 같은 모양.

엔진·모델 시험용이다. 실제 데이터(A 담당)가 나오기 전 개발과, "심은 신호 회수" 시험에 쓴다.

심는 신호
- 종목마다 숨은 값 s[t] (AR(1), 분산 1). t일 종가 시점에 알려진 정보다.
- 일간 수익률 r[d] = 시장 + 잡음 + beta * s[d-2].
  y5[t] = close[t+6]/close[t+1]-1 은 r[t+2..t+6] 의 복리이므로 s[t..t+4] 가 들어간다.
- 표 모델용: 특징 f_sig = s[t] (그대로), f_noise* 는 무관한 잡음.
- 시퀀스 모델용: 거래량 = 기준 * exp(vol_gamma * s[t] + 잡음). 원시 OHLCV 창에서 s 를 읽어낼 수 있다.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def make_label(panel):
    """규약의 정답: y5 = close[t+6]/close[t+1]-1, y5_rank = 같은 날 순위를 [-0.5, 0.5] 로.

    (정식 구현은 A 담당. 이것은 합성 데이터와 시험에서 쓰는 참조 구현이다.)
    """
    c = panel.pivot(index="date", columns="ticker", values="close").sort_index()
    y = c.shift(-6) / c.shift(-1) - 1
    n = y.notna().sum(axis=1)
    rk = (y.rank(axis=1) - 1).div((n - 1).where(n > 1), axis=0) - 0.5
    out = pd.DataFrame({"y5": y.stack(future_stack=True), "y5_rank": rk.stack(future_stack=True)}).reset_index()
    out = out.merge(panel[["date", "ticker"]], on=["date", "ticker"])  # 패널에 있는 행만
    return out.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def make_synth(n_tickers=40, start="2001-01-01", end="2014-12-31", seed=0, beta=0.004, rho=0.9,
               n_noise=4, vol_gamma=0.5, late_frac=0.0):
    """-> (panel, feat, label). late_frac: 중간에 상장하는 종목 비율(앞부분 행이 없음)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end).astype("datetime64[ns]")
    T, N = len(dates), n_tickers
    tickers = np.array([f"S{i:03d}" for i in range(N)])
    eps = rng.standard_normal((T, N))
    s = np.empty((T, N))
    s[0] = eps[0]
    for t in range(1, T):
        s[t] = rho * s[t - 1] + np.sqrt(1 - rho ** 2) * eps[t]
    r = 0.0003 + 0.01 * rng.standard_normal((T, 1)) + 0.015 * rng.standard_normal((T, N))
    r[2:] += beta * s[:-2]
    close = 50.0 * np.exp(rng.normal(0, 0.5, N)) * np.cumprod(1 + r, axis=0)
    prev = np.vstack([close[:1], close[:-1]])
    open_ = prev * (1 + 0.003 * rng.standard_normal((T, N)))
    high = np.maximum(open_, close) * (1 + np.abs(0.004 * rng.standard_normal((T, N))))
    low = np.minimum(open_, close) * (1 - np.abs(0.004 * rng.standard_normal((T, N))))
    volume = 1e6 * np.exp(vol_gamma * s + 0.2 * rng.standard_normal((T, N)))

    alive = np.ones((T, N), dtype=bool)
    for j in rng.choice(N, int(round(late_frac * N)), replace=False):
        alive[: rng.integers(T // 10, T // 2), j] = False
    m = alive.ravel()
    d = np.repeat(dates.values, N)[m]
    k = np.tile(tickers, T)[m]
    panel = pd.DataFrame({"date": d, "ticker": k, "open": open_.ravel()[m], "high": high.ravel()[m],
                          "low": low.ravel()[m], "close": close.ravel()[m], "volume": volume.ravel()[m]})
    feat = pd.DataFrame({"date": d, "ticker": k, "f_sig": s.ravel()[m].astype("float32")})
    for i in range(n_noise):
        feat[f"f_noise{i}"] = rng.standard_normal(m.sum()).astype("float32")
    return panel, feat, make_label(panel)


def write_synth(data_dir, universe="syn", **kw):
    """규약 경로(data/panel_<u>.parquet 등)로 저장."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    panel, feat, label = make_synth(**kw)
    panel.to_parquet(data_dir / f"panel_{universe}.parquet", index=False)
    feat.to_parquet(data_dir / f"feat_{universe}.parquet", index=False)
    label.to_parquet(data_dir / f"label_{universe}.parquet", index=False)
    return panel, feat, label
