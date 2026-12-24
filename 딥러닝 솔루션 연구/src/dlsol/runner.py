"""워크포워드 실행기: 모든 창에서 모델을 학습하고 테스트 예측을 모아 저장한다.

모델 규약
    model.fit(train, valid)      # 표: date, ticker, (f_*), y5, y5_rank. 정답 없는 행은 이미 빠져 있다.
    model.predict(df) -> ndarray # df 행 순서대로 점수(높을수록 매수). 못 내는 행은 NaN.
    model.info                   # (선택) dict: 에폭 수, 검증 IC 등 기록용

저장
- 조각: results/preds/_parts/<이름>_<유니버스>/w<창>_s<씨앗>.parquet (+ .json 기록).
  창·씨앗 하나가 끝날 때마다 쓴다. 다시 실행하면 있는 조각은 건너뛴다(끊겨도 이어 돌리기).
- 완성: results/preds/<이름>_<유니버스>.parquet (date, ticker, pred, window, seed),
        results/logs/<이름>_<유니버스>.csv (창·씨앗별 학습 IC, 학습 시간 등).
- 조각 폴더의 config.json 에 실행 설정을 남기고, 설정이 다르면 섞이지 않게 멈춘다.

출처: 3차 연구 `차트 아록리즘 분석/src/lab_core.py` run_model 을 바탕으로, 창 단위 중간 저장과
검증 구간 분리, 씨앗 반복을 더했다.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import RESULTS, shuffle_within_date
from .metrics import mean_ic
from .preds import PRED_COLS
from .splits import make_windows

LABEL_COLS = ["y5", "y5_rank"]   # predict 에 넘기는 표에서 뺀다(정답 열이 모델 입력에 섞이지 않게, 2026-12-20 사후 구조 보완)


def _atomic_parquet(df, path):
    tmp = Path(str(path) + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def run_model(name, source, make_model, seeds=(0,), date_stride=1, valid_stride=1, shuffle_labels=False,
              out_dir=None, windows=None, only_windows=None, train_ic_step=5, log=print):
    """make_model(seed) -> 새 모델. 반환: 완성된 예측 DataFrame(일부 창만 돌렸으면 그때까지의 조각 합).

    date_stride: 학습 날짜를 몇 일 간격으로 뽑을지(속도용, 딥러닝). valid_stride: 검증 날짜 간격.
    shuffle_labels: 정답 섞기 점검(학습·검증 정답을 같은 날 안에서 섞음).
    """
    out_dir = Path(out_dir) if out_dir else RESULTS
    tag = f"{name}_{source.universe}"
    parts = out_dir / "preds" / "_parts" / tag
    parts.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    wins = windows if windows is not None else make_windows(source.calendar)
    cfg = {"name": name, "universe": source.universe, "date_stride": date_stride, "valid_stride": valid_stride,
           "shuffle_labels": shuffle_labels, "n_windows": len(wins),
           "first_test": str(wins[0].test_dates[0].date()), "last_test": str(wins[-1].test_dates[-1].date())}
    cfg_path = parts / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old != cfg:
            raise RuntimeError(f"{parts} 의 기존 조각과 설정이 다름: {old} != {cfg}. 폴더를 지우거나 이름을 바꿔 실행")
    else:
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

    for w in wins:
        if only_windows is not None and w.number not in only_windows:
            continue
        todo = [s for s in seeds if not (parts / f"w{w.number:02d}_s{s}.parquet").exists()]
        if not todo:
            log(f"[건너뜀] {tag} 창{w.number}: 조각 있음")
            continue
        fit_dates, valid_dates = w.fit_dates[::date_stride], w.valid_dates[::valid_stride]
        fit = source.frame(fit_dates[0], fit_dates[-1], fit_dates).dropna(subset=["y5_rank"]).reset_index(drop=True)
        valid = source.frame(valid_dates[0], valid_dates[-1], valid_dates).dropna(subset=["y5_rank"]).reset_index(drop=True)
        test = source.frame(w.test_dates[0], w.test_dates[-1])
        # 자동 점검: 모델에 주는 표의 날짜가 창 정의를 벗어나지 않는지
        assert fit["date"].max() <= w.fit_dates[-1] and valid["date"].min() >= w.valid_dates[0]
        assert valid["date"].max() <= w.valid_dates[-1] < w.test_dates[0] <= test["date"].min()
        if shuffle_labels:
            fit = shuffle_within_date(fit, seed=1000 + w.number)
            valid = shuffle_within_date(valid, seed=2000 + w.number)
        sub = fit[fit["date"].isin(pd.DatetimeIndex(np.unique(fit["date"]))[::train_ic_step])].reset_index(drop=True)
        for s in todo:
            t0 = time.time()
            m = make_model(s)
            m.fit(fit, valid)
            fit_sec = time.time() - t0
            pred = np.asarray(m.predict(test.drop(columns=LABEL_COLS)), dtype="float64")
            assert len(pred) == len(test), "predict 길이가 입력과 다름"
            out = pd.DataFrame({"date": test["date"].to_numpy(), "ticker": test["ticker"].to_numpy(),
                                "pred": pred, "window": np.int16(w.number), "seed": np.int16(s)})
            out = out[np.isfinite(out["pred"])].reset_index(drop=True)
            tr_ic = mean_ic(sub.assign(pred=np.asarray(m.predict(sub.drop(columns=LABEL_COLS)), dtype="float64")), "pred", "y5")
            te_n = int(test["y5"].notna().sum())
            rec = {"model": name, "universe": source.universe, "window": w.number, "phase": w.phase, "seed": int(s),
                   "test_year": w.test_year, "fit_rows": len(fit), "valid_rows": len(valid), "test_rows": len(out),
                   "test_rows_labeled": te_n, "train_ic": tr_ic, "fit_sec": round(fit_sec, 1),
                   **{k: v for k, v in getattr(m, "info", {}).items()}}
            _atomic_parquet(out, parts / f"w{w.number:02d}_s{s}.parquet")
            (parts / f"w{w.number:02d}_s{s}.json").write_text(json.dumps(rec, ensure_ascii=False, default=float), encoding="utf-8")
            log(f"{tag} 창{w.number}({w.phase}, 테스트 {w.test_year}~) 씨앗{s}: 학습 {fit_sec:.0f}초 "
                f"행 {len(fit)} 학습IC {tr_ic:+.4f} " + " ".join(f"{k}={v}" for k, v in getattr(m, 'info', {}).items() if k != 'epoch_sec'))
            del m
        del fit, valid, test, sub
    return collect(name, source.universe, out_dir)


def collect(name, universe, out_dir=None):
    """조각을 모아 완성 파일과 기록 파일을 쓴다."""
    out_dir = Path(out_dir) if out_dir else RESULTS
    tag = f"{name}_{universe}"
    parts = out_dir / "preds" / "_parts" / tag
    files = sorted(parts.glob("w*_s*.parquet"))
    if not files:
        return pd.DataFrame(columns=PRED_COLS)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.sort_values(["date", "ticker", "seed"], kind="stable").reset_index(drop=True)[PRED_COLS]
    assert not df.duplicated(["date", "ticker", "seed"]).any(), "조각 사이에 (date, ticker, seed) 중복"
    _atomic_parquet(df, out_dir / "preds" / f"{tag}.parquet")
    logs = [json.loads(f.with_suffix(".json").read_text(encoding="utf-8")) for f in files if f.with_suffix(".json").exists()]
    pd.DataFrame(logs).to_csv(out_dir / "logs" / f"{tag}.csv", index=False, encoding="utf-8-sig")
    return df


def load_preds(name, universe, out_dir=None):
    out_dir = Path(out_dir) if out_dir else RESULTS
    df = pd.read_parquet(out_dir / "preds" / f"{name}_{universe}.parquet")
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df


def load_log(name, universe, out_dir=None):
    p = (Path(out_dir) if out_dir else RESULTS) / "logs" / f"{name}_{universe}.csv"
    return pd.read_csv(p) if p.exists() else None


def latest_window(calendar, train_years=8):
    """오늘 순위용 창: 패널 마지막 날을 '테스트 시작일'로 보고 직전 train_years 년으로 학습(테스트 구간 없음).

    make_windows 와 같은 규칙: 마지막 PURGE 거래일 제외 → 그 끝 VALID_DAYS 일이 검증 → 검증 앞 PURGE 일 제외 → 나머지가 학습.
    마지막 학습·검증일의 정답(t+6)은 마지막 날까지 안에서 끝난다.
    """
    from .splits import PURGE, VALID_DAYS, Window, calendar_of, check_window
    cal = calendar_of(calendar)
    last = cal[-1]
    train = cal[(cal > last - pd.DateOffset(years=train_years)) & (cal < last)]
    usable = train[:-PURGE]
    valid = usable[-VALID_DAYS:]
    fit = usable[:-(VALID_DAYS + PURGE)]
    w = Window(-1, "today", last.year, fit, valid, cal[-1:])
    check_window(w, cal, PURGE)
    return w


def predict_latest(name, source, make_model, seed=0, date_stride=1, log=print):
    """최근 창으로 한 번 학습하고 마지막 날 순위표를 돌려준다. -> (DataFrame rank, ticker, pred, pct, date), Window"""
    w = latest_window(source.calendar)
    fit_dates = w.fit_dates[::date_stride]
    fit = source.frame(fit_dates[0], fit_dates[-1], fit_dates).dropna(subset=["y5_rank"]).reset_index(drop=True)
    valid = source.frame(w.valid_dates[0], w.valid_dates[-1]).dropna(subset=["y5_rank"]).reset_index(drop=True)
    today = source.frame(w.test_dates[0], w.test_dates[0])
    t0 = time.time()
    m = make_model(seed)
    m.fit(fit, valid)
    pred = np.asarray(m.predict(today.drop(columns=LABEL_COLS)), dtype="float64")
    log(f"{name}_{source.universe} 오늘 순위: 학습 {fit_dates[0].date()}~{fit_dates[-1].date()}({len(fit)}행) "
        f"검증 {w.valid_dates[0].date()}~{w.valid_dates[-1].date()} 기준일 {w.test_dates[0].date()} 학습 {time.time() - t0:.0f}초")
    out = pd.DataFrame({"date": today["date"].to_numpy(), "ticker": today["ticker"].to_numpy(), "pred": pred})
    out = out[np.isfinite(out["pred"])].sort_values(["pred", "ticker"], ascending=[False, True], kind="stable")
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["pct"] = out["pred"].rank(pct=True)
    return out.reset_index(drop=True), w
