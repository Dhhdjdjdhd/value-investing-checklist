"""예측 파일(date, ticker, pred, window, seed) 다루기: 씨앗 합치기, 모델 순위 평균(ens)."""
import pandas as pd

PRED_COLS = ["date", "ticker", "pred", "window", "seed"]


def rank_pct(df, col="pred", by="date"):
    """같은 날 안에서 순위를 (0, 1] 로."""
    return df.groupby(by)[col].rank(pct=True)


def combine_seeds(preds):
    """씨앗이 여럿이면 (씨앗, 날짜)별 순위로 바꿔 씨앗 평균. 하나면 그대로.

    -> date, ticker, pred, window (seed 열 없음), (date, ticker) 유일.
    """
    p = preds[PRED_COLS].dropna(subset=["pred"])
    if p["seed"].nunique() > 1:
        p = p.assign(pred=p.groupby(["seed", "date"])["pred"].rank(pct=True))
        p = p.groupby(["date", "ticker"], as_index=False).agg(pred=("pred", "mean"), window=("window", "first"))
    else:
        p = p.drop(columns="seed")
    assert not p.duplicated(["date", "ticker"]).any(), "예측에 (date, ticker) 중복"
    return p.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def ensemble(pred_list):
    """모델별 예측 -> 날짜별 순위 평균. 모든 모델에 예측이 있는 행만 남긴다. 추가 학습 없음."""
    out = None
    for i, p in enumerate(pred_list):
        c = combine_seeds(p)
        c[f"r{i}"] = rank_pct(c)
        c = c[["date", "ticker", "window", f"r{i}"]]
        out = c if out is None else out.merge(c.drop(columns="window"), on=["date", "ticker"], how="inner")
    out["pred"] = out[[f"r{i}" for i in range(len(pred_list))]].mean(axis=1)
    out["seed"] = 0
    return out[PRED_COLS].sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
