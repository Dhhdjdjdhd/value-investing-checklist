"""Kronos 무학습(zero-shot) CPU 실행기 (작업자 B, 2~3단계).

    py -3.12 src/dlsol/kronos_runner.py fetch  --model small          # 가중치 내려받기 -> _refs/hf/
    py -3.12 src/dlsol/kronos_runner.py speed  --csv <일봉 CSV>        # 속도 측정 -> results/kronos_speed.json
    py -3.12 src/dlsol/kronos_runner.py run    --universe u1          # 예측 -> results/preds/kronos_u1.parquet

무엇을 하나
- 공개 가중치 그대로(미세조정 없음), t일까지의 OHLCV L일을 넣어 6거래일을 생성하고
  `pred = 예측종가[t+6] / 예측종가[t+1] − 1` 을 낸다(정답 y5 = close[t+6]/close[t+1]−1 과 같은 구간,
  매니저 2026-12-19 결정). 표본이 여러 개면 표본 경로의 평균 종가로 계산한다. 높을수록 매수.
- 예측 날짜는 C 엔진의 재조정 격자와 같다: 모든 워크포워드 창의 테스트 날짜를 이어 붙여 5거래일마다 하나
  (`dlsol.backtest.backtest_preds` 의 `pdates[0::5]`, 첫 테스트일부터 셈).
- 거래대금(amount)은 원본이 없을 때 쓰는 대용식 volume × (O+H+L+C)/4 그대로다.
- 모델 코드는 `_refs/Kronos/model/{__init__,kronos,module}.py` 를 읽어 본 뒤 그대로 불러온다
  (출처: github.com/shiyu-coder/Kronos, MIT, 커밋 67b630e). 가중치는 Hugging Face `NeoQuasar/*` 의
  `model.safetensors`(피클 아님)만 받는다.
- 정규화는 원본 `KronosPredictor.predict_batch` 와 같다: 창 안의 평균·표준편차(z-score), ±5 자르기.
  창은 t일에서 끝나므로 t일 이후 자료가 예측에 들어가지 않는다(절단 불변).
- 미래 6일의 날짜 표식(요일·일·월)은 실제 달력 대신 `t + 영업일`로 만든다. 휴장일은 모른다고 가정한다.

깨끗한 구간
- 논문(arXiv 2508.02739 v1, 부록 D "Forecasting Task Setup"): "The pre-training data for Kronos extends
  up to June 2024." / 시험 구간은 2024년 7월부터. 나스닥 주식·ETF가 사전학습에 포함됨(표 13).
- 따라서 `CLEAN_START = 2024-07-01`. 그 이전 날짜의 예측은 참고용이다.

설정은 성적을 보기 전에 속도 측정만으로 고정한다(공통지침 8).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
REFS = ROOT / "_refs"
KRONOS_SRC = REFS / "Kronos"
HF_DIR = REFS / "hf"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
LOCK = RESULTS / "run.lock"

CLEAN_START = "2024-07-01"     # 사전학습 종료(2024-06) 다음 달
HORIZON = 6                    # 생성 길이: t+1 … t+6. pred = 종가[t+6]/종가[t+1] − 1
STEP = 5                       # 주 1회(5거래일마다) 예측

# 모델 이름 -> (예측기 저장소, 토크나이저 저장소, 최대 문맥)
MODELS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}

# 논문 표 6 "Return Forecasting": T=0.6, top_p=0.90, N=10. 표본 수 N은 속도 측정 뒤 고정한다.
DEFAULT_T = 0.6
DEFAULT_TOP_P = 0.9

PRICE_COLS = ["open", "high", "low", "close"]


# --------------------------------------------------------------------------- 가중치

def _local_dir(repo: str) -> Path:
    return HF_DIR / repo.replace("/", "__")


def fetch(model: str) -> None:
    """config.json 과 model.safetensors 만 받는다."""
    from huggingface_hub import hf_hub_download

    for repo in MODELS[model][:2]:
        d = _local_dir(repo)
        d.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "model.safetensors"):
            p = hf_hub_download(repo, fn, local_dir=str(d))
            print(f"{repo}/{fn} -> {p} ({os.path.getsize(p) / 1e6:.1f} MB)")


def load(model: str = "small", threads: int = 8):   # 공통지침 4항(2026-12-20 인계 후 8, 원 PC 2)
    """(tokenizer, model, max_context) 를 평가 모드로 돌려준다."""
    torch.set_num_threads(threads)
    if str(KRONOS_SRC) not in sys.path:
        sys.path.insert(0, str(KRONOS_SRC))
    from model import Kronos, KronosTokenizer  # _refs/Kronos/model (읽어 본 3개 파일)

    repo_m, repo_t, max_ctx = MODELS[model]
    for repo in (repo_m, repo_t):
        if not (_local_dir(repo) / "model.safetensors").exists():
            raise FileNotFoundError(f"가중치 없음: {repo}. 먼저 `fetch --model {model}` 실행")
    tok = KronosTokenizer.from_pretrained(str(_local_dir(repo_t)))
    mdl = Kronos.from_pretrained(str(_local_dir(repo_m)))
    tok.eval()
    mdl.eval()
    return tok, mdl, max_ctx


# --------------------------------------------------------------------------- 예측

def _stamps(dates: pd.DatetimeIndex) -> np.ndarray:
    """원본 calc_time_stamps 와 같은 순서: minute, hour, weekday, day, month."""
    return np.stack(
        [dates.minute, dates.hour, dates.day_of_week, dates.day, dates.month], axis=1
    ).astype(np.float32)


def make_window(df: pd.DataFrame, L: int):
    """한 종목의 t일까지 일봉(df, date 오름차순, 마지막 행이 t일)에서 입력 하나를 만든다.

    반환: x[L, 6] (정규화 전: open, high, low, close, volume, amount), x_stamp[L, 5], y_stamp[H, 5]
    자료가 L행보다 적거나 결측이 있으면 None.
    """
    if len(df) < L:
        return None
    w = df.iloc[-L:]
    x = w[PRICE_COLS + ["volume"]].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or (x[:, :4] <= 0).any():
        return None
    amount = x[:, 4] * x[:, :4].mean(axis=1)          # 원본과 같은 대용값: 거래량 × OHLC 평균
    x = np.concatenate([x, amount[:, None]], axis=1).astype(np.float32)
    d = pd.DatetimeIndex(w["date"])
    future = pd.bdate_range(d[-1] + pd.Timedelta(days=1), periods=HORIZON)
    return x, _stamps(d), _stamps(future)


@torch.no_grad()
def predict_batch(tok, mdl, max_ctx, xs, x_stamps, y_stamps, *, T=DEFAULT_T, top_p=DEFAULT_TOP_P,
                  sample_count=1, seed=0, clip=5.0) -> np.ndarray:
    """xs: [B, L, 6] 원시값. 반환: 예측 종가 경로 [B, HORIZON] = t+1 … t+6 (표본 평균, 원래 단위).

    원본 `KronosPredictor.predict_batch` 의 정규화 → `auto_regressive_inference` → 역정규화를 따른다.
    """
    from model.kronos import auto_regressive_inference

    xs = np.asarray(xs, dtype=np.float32)
    mean = xs.mean(axis=1, keepdims=True)
    std = xs.std(axis=1, keepdims=True)
    xn = np.clip((xs - mean) / (std + 1e-5), -clip, clip)
    torch.manual_seed(seed)
    preds = auto_regressive_inference(
        tok, mdl,
        torch.from_numpy(xn),
        torch.from_numpy(np.asarray(x_stamps, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_stamps, dtype=np.float32)),
        max_ctx, HORIZON, clip, T, 0, top_p, sample_count, False,
    )                                               # [B, L+H(문맥 한도 내), 6]
    preds = preds[:, -HORIZON:, :] * (std + 1e-5) + mean
    return preds[:, :, 3]                           # close


def predict_date(tok, mdl, max_ctx, panel_by_ticker: dict, t, L: int, *, sample_count: int, seed: int,
                 batch: int = 32, T=DEFAULT_T, top_p=DEFAULT_TOP_P) -> pd.DataFrame:
    """t일의 전 종목 예측. panel_by_ticker[ticker] = date 오름차순 DataFrame."""
    t = pd.Timestamp(t)
    tickers, xs, xst, yst = [], [], [], []
    for tk, df in panel_by_ticker.items():
        pos = df["date"].searchsorted(t, side="right")
        if pos == 0 or df["date"].iat[pos - 1] != t:      # 그날 거래가 없으면 건너뜀
            continue
        win = make_window(df.iloc[:pos], L)                # t일 이후 행은 넘기지 않는다
        if win is None:
            continue
        tickers.append(tk)
        xs.append(win[0]); xst.append(win[1]); yst.append(win[2])
    out = []
    for i in range(0, len(tickers), batch):
        sl = slice(i, i + batch)
        pc = predict_batch(tok, mdl, max_ctx, np.stack(xs[sl]), np.stack(xst[sl]), np.stack(yst[sl]),
                           T=T, top_p=top_p, sample_count=sample_count, seed=seed + i)
        out.append(pc[:, -1] / pc[:, 0] - 1.0)          # 예측종가[t+6] / 예측종가[t+1] − 1
    if not tickers:
        return pd.DataFrame(columns=["date", "ticker", "pred"])
    return pd.DataFrame({"date": t, "ticker": tickers, "pred": np.concatenate(out)})


# --------------------------------------------------------------------------- 잠금

def acquire_lock(job: str, wait_min: float = 0.0) -> None:
    """잠금을 배타적으로 만든다. 이미 있으면 wait_min 분까지 20초마다 다시 본다. 남은 메모리 1.5GB 미만이어도 기다린다."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + wait_min * 60
    while True:
        why = None
        if free_gb() < 1.5:
            why = f"남은 메모리 {free_gb():.2f}GB < 1.5GB"
        else:
            try:
                with open(LOCK, "x", encoding="utf-8") as f:
                    f.write(f"B | {job} | {datetime.now():%Y-%m-%d %H:%M:%S}")
                return
            except FileExistsError:
                why = f"run.lock 있음: {LOCK.read_text(encoding='utf-8-sig').strip()!r}"
        if time.time() >= deadline:
            raise SystemExit(why + " — 시작하지 않음")
        print(f"[{datetime.now():%H:%M:%S}] 대기: {why}", flush=True)
        time.sleep(20)


def release_lock() -> None:
    if LOCK.exists() and LOCK.read_text(encoding="utf-8-sig").startswith("B |"):
        LOCK.unlink()


def free_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 1e9


# --------------------------------------------------------------------------- 속도 측정

def read_csv_daily(path: str, ticker: str | None = None) -> pd.DataFrame:
    """date, open, high, low, close, (adj_close), volume CSV → 수정주가 패널 형식. parquet 패널이면 ticker 하나를 뽑는다."""
    if str(path).endswith(".parquet"):
        df = pd.read_parquet(path)
        df = df[df["ticker"] == (ticker or df["ticker"].iloc[0])]
        return df.sort_values("date").reset_index(drop=True)[["date"] + PRICE_COLS + ["volume"]]
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    if "adj_close" in df.columns:
        k = df["adj_close"] / df["close"]
        for c in PRICE_COLS:
            df[c] = df[c] * k
    return df[["date"] + PRICE_COLS + ["volume"]].dropna()


def speed(csv: str, models, contexts, samples, batch: int, reps: int, ticker=None, tag="", wait_min=0.0) -> None:
    """같은 종목의 서로 다른 날짜 `batch`개를 한 묶음으로 넣어 묶음당 시간을 잰다(성적은 보지 않는다)."""
    df = read_csv_daily(csv, ticker)
    acquire_lock(f"kronos speed {tag}", wait_min)
    try:
        _speed(df, models, contexts, samples, batch, reps, tag)
    finally:
        release_lock()


def _speed(df, models, contexts, samples, batch, reps, tag) -> None:
    res = []
    out = RESULTS / "kronos_speed.json"
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    for m in models:
        t0 = time.perf_counter()
        tok, mdl, max_ctx = load(m)
        load_s = time.perf_counter() - t0
        n_par = sum(p.numel() for p in mdl.parameters()) / 1e6
        for L in contexts:
            if L + HORIZON > max_ctx:
                continue
            ends = [len(df) - 20 * k for k in range(batch)]
            wins = [make_window(df.iloc[:e], L) for e in ends]
            xs, xst, yst = (np.stack([w[i] for w in wins]) for i in range(3))
            for n in samples:
                ts = []
                for r in range(reps):
                    t0 = time.perf_counter()
                    predict_batch(tok, mdl, max_ctx, xs, xst, yst, sample_count=n, seed=r)
                    ts.append(time.perf_counter() - t0)
                sec = float(np.median(ts))
                row = {"model": m, "params_M": round(n_par, 1), "context": L, "samples": n, "batch": batch,
                       "sec_per_batch": round(sec, 3), "sec_per_forecast": round(sec / batch, 4),
                       "load_s": round(load_s, 1), "free_gb": round(free_gb(), 2), "tag": tag,
                       "at": f"{datetime.now():%H:%M:%S}"}
                print(row, flush=True)
                res.append(row)
                out.write_text(json.dumps(old + res, ensure_ascii=False, indent=1), encoding="utf-8")
        del tok, mdl
    print("저장:", out)


# --------------------------------------------------------------------------- 전체 실행

def signal_grid(dates) -> pd.DatetimeIndex:
    """C 엔진과 같은 재조정 날짜: 모든 창의 테스트 날짜(첫 테스트일부터 끝까지)를 이어 STEP 거래일마다 하나."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from dlsol.splits import make_windows
    test = pd.DatetimeIndex(sorted({d for w in make_windows(dates) for d in w.test_dates}))
    return test[::STEP]


def run(universe: str, model: str, L: int, sample_count: int, start: str, end: str | None, seed: int,
        batch: int, window_of=None, max_hours: float | None = None, wait_min: float = 0.0) -> None:
    """주 1회(STEP 거래일마다) 예측. 날짜 하나가 끝날 때마다 조각 파일을 남겨 이어 달릴 수 있다."""
    panel = pd.read_parquet(ROOT / "data" / f"panel_{universe}.parquet")
    panel = panel.sort_values(["ticker", "date"])
    by_tk = {tk: g.reset_index(drop=True) for tk, g in panel.groupby("ticker", sort=False)}
    grid = signal_grid(panel["date"])
    grid = grid[grid >= pd.Timestamp(start)]
    if end:
        grid = grid[grid <= pd.Timestamp(end)]

    part_dir = PREDS / f"_kronos_{universe}_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    acquire_lock(f"kronos run {universe} {model} L={L} N={sample_count}", wait_min)
    t_begin = time.perf_counter()
    try:
        tok, mdl, max_ctx = load(model)
        for i, t in enumerate(grid):
            f = part_dir / f"{t:%Y%m%d}.parquet"
            if f.exists():
                continue
            if max_hours and (time.perf_counter() - t_begin) > max_hours * 3600:
                print("시간 한도 도달, 중단(다시 실행하면 이어서 함)")
                break
            t0 = time.perf_counter()
            d = predict_date(tok, mdl, max_ctx, by_tk, t, L, sample_count=sample_count,
                             seed=seed * 100003 + int(t.strftime("%Y%m%d")), batch=batch)
            d.to_parquet(f, index=False)
            print(f"[{i + 1}/{len(grid)}] {t:%Y-%m-%d} n={len(d)} {time.perf_counter() - t0:.1f}s "
                  f"free={free_gb():.2f}GB", flush=True)
    finally:
        release_lock()

    parts = sorted(part_dir.glob("*.parquet"))
    if parts:
        out = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
        out["window"] = [int(window_of(d)) for d in out["date"]] if window_of else -1
        out["seed"] = seed
        out["clean"] = out["date"] >= pd.Timestamp(CLEAN_START)   # 판정에 쓰는 구간 표시(규약 외 보조 열)
        out = out.sort_values(["date", "ticker"]).reset_index(drop=True)
        dst = PREDS / f"kronos_{universe}.parquet"
        out.to_parquet(dst, index=False)
        print(f"저장: {dst} 행 {len(out)} 날짜 {out['date'].nunique()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch"); p.add_argument("--model", default="small", choices=MODELS)
    p = sub.add_parser("speed")
    p.add_argument("--csv", required=True)
    p.add_argument("--models", nargs="+", default=["mini", "small"])
    p.add_argument("--contexts", nargs="+", type=int, default=[64, 128, 256])
    p.add_argument("--samples", nargs="+", type=int, default=[1, 5, 10])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--ticker", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--wait-min", type=float, default=0.0)
    p = sub.add_parser("run")
    p.add_argument("--universe", default="u1")
    p.add_argument("--model", default="small", choices=MODELS)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--start", default=CLEAN_START)
    p.add_argument("--end", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--wait-min", type=float, default=0.0)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.model)
    elif a.cmd == "speed":
        speed(a.csv, a.models, a.contexts, a.samples, a.batch, a.reps, a.ticker, a.tag, a.wait_min)
    else:
        # C의 창 번호 규약: dlsol.splits.make_windows 의 Window.number (테스트 날짜가 속한 창)
        sys.path.insert(0, str(ROOT / "src"))
        from dlsol.splits import make_windows
        cal = pd.read_parquet(ROOT / "data" / f"panel_{a.universe}.parquet", columns=["date"])["date"]
        w_by_date = {d: w.number for w in make_windows(cal) for d in w.test_dates}
        window_of = lambda d: w_by_date.get(pd.Timestamp(d), -1)
        run(a.universe, a.model, a.context, a.samples, a.start, a.end, a.seed, a.batch,
            window_of=window_of, max_hours=a.max_hours, wait_min=a.wait_min)


if __name__ == "__main__":
    main()
