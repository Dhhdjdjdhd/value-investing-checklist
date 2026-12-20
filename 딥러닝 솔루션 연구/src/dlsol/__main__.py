"""명령줄. `딥러닝 솔루션 연구/` 에서 PYTHONPATH=src 로 실행한다.

  py -3.12 -m dlsol windows --universe u1                  창 목록 보기
  py -3.12 -m dlsol run --model gru --universe u1          워크포워드 학습·예측(잠금을 잡고, 끊기면 같은 명령으로 이어 돌림)
  py -3.12 -m dlsol ens --universe u1                      lgb+gru+patchtst 순위 평균
  py -3.12 -m dlsol eval --model lgb --universe u1         구간별 요약 -> results/eval/
  py -3.12 -m dlsol speed --model gru --universe u1        속도 측정(성적은 보지 않음)
  py -3.12 -m dlsol synth --universe syn                   합성 데이터를 data/ 에 쓰기
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from .data import DATA, RESULTS, DataSource
from .lock import free_mb, run_lock
from .models import DEFAULT_SEEDS, ENS_MEMBERS, KIND, make
from .splits import make_windows


def cmd_windows(a):
    src = DataSource(a.universe, "seq")
    for w in make_windows(src.calendar):
        print(w.describe())


def cmd_run(a):
    from .runner import run_model
    src = DataSource(a.universe, KIND[a.model])
    seeds = tuple(range(a.seeds)) if a.seeds else DEFAULT_SEEDS[a.model]
    kw = {"verbose": True} if KIND[a.model] == "seq" else {}
    name = a.model + ("_shuf" if a.shuffle else "")
    with run_lock("C", f"run {name} {a.universe}"):
        t0 = time.time()
        run_model(name, src, make(a.model, src, **kw), seeds=seeds, date_stride=a.date_stride,
                  valid_stride=a.valid_stride, shuffle_labels=a.shuffle, only_windows=a.windows,
                  log=lambda s: print(s, f"| 남은 메모리 {free_mb():.0f}MB", flush=True))
        print(f"끝: {name}_{a.universe} {time.time() - t0:.0f}초")


def cmd_ens(a):
    from .preds import ensemble
    from .runner import load_preds
    out = ensemble([load_preds(m, a.universe) for m in ENS_MEMBERS])
    out.to_parquet(RESULTS / "preds" / f"ens_{a.universe}.parquet", index=False)
    print(f"ens_{a.universe}: {len(out)}행, {out['date'].min().date()}~{out['date'].max().date()}")


def cmd_eval(a):
    from .evaluate import evaluate_preds
    from .runner import load_log, load_preds
    src = DataSource(a.universe, "seq")
    spy = None
    if (DATA / "panel_u2.parquet").exists():
        u2 = pd.read_parquet(DATA / "panel_u2.parquet", columns=["date", "ticker", "close"])
        s = u2[u2["ticker"] == "SPY"]
        if len(s):
            spy = pd.Series(s["close"].to_numpy(), index=pd.to_datetime(s["date"]).astype("datetime64[ns]"))
    summ, yearly = evaluate_preds(load_preds(a.model, a.universe), src.label, src.panel,
                                  log=load_log(a.model, a.universe), spy_close=spy, n_trials=a.n_trials)
    out = RESULTS / "eval"
    out.mkdir(parents=True, exist_ok=True)
    summ.insert(0, "model", a.model)
    summ.insert(1, "universe", a.universe)
    summ.to_csv(out / f"summary_{a.model}_{a.universe}.csv", index=False, encoding="utf-8-sig")
    yearly.to_csv(out / f"yearly_ic_{a.model}_{a.universe}.csv", encoding="utf-8-sig")
    print(summ.T.to_string())


def cmd_speed(a):
    """한 창(첫 창) 크기로 배치 n개의 학습 시간과 예측 시간을 잰다. 검증·테스트 성적은 계산하지 않는다."""
    import torch
    from .models.deep import BATCH, NETS, predict_net
    src = DataSource(a.universe, "seq")
    w = make_windows(src.calendar)[a.window]
    store = src.seqstore
    fit = src.frame(w.fit_dates[0], w.fit_dates[-1]).dropna(subset=["y5_rank"])
    g = store.locate(fit)
    y = fit["y5_rank"].to_numpy("float32")[g >= 0]
    g = g[g >= 0]
    n_valid = int((store.locate(src.frame(w.valid_dates[0], w.valid_dates[-1])) >= 0).sum())
    n_test = int((store.locate(src.frame(w.test_dates[0], w.test_dates[-1])) >= 0).sum())
    rec = {"universe": a.universe, "window": w.number, "fit_samples": int(len(g)), "valid_samples": n_valid,
           "test_samples": n_test, "batches_per_epoch": int(np.ceil(len(g) / BATCH)), "free_mb_start": round(free_mb())}
    with run_lock("C", f"speed {a.model} {a.universe}"):
        for name in a.model.split(","):
            torch.manual_seed(0)
            rng = np.random.default_rng(0)
            net = NETS[name]()
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
            net.train()
            ts, tg = [], 0.0
            for k in range(a.batches + 2):
                b = rng.choice(len(g), BATCH, replace=False)
                t0 = time.perf_counter()
                xb = torch.from_numpy(store.gather(g[b]))
                t1 = time.perf_counter()
                opt.zero_grad()
                torch.nn.functional.mse_loss(net(xb), torch.from_numpy(y[b])).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                if k >= 2:                # 처음 2개는 준비 운동
                    ts.append(time.perf_counter() - t0)
                    tg += t1 - t0
            t0 = time.perf_counter()
            predict_net(net, store, g[: 4096 * 3])
            pred_per_1k = (time.perf_counter() - t0) / (4096 * 3) * 1000
            bsec = float(np.median(ts))
            rec[name] = {"sec_per_batch": round(bsec, 3), "gather_share": round(tg / sum(ts), 3),
                         "train_sec_per_epoch": round(bsec * rec["batches_per_epoch"], 1),
                         "predict_sec_per_1k": round(pred_per_1k, 4),
                         "valid_sec_per_epoch": round(pred_per_1k * n_valid / 1000, 1),
                         "params": int(sum(p.numel() for p in net.parameters()))}
            print(name, rec[name], flush=True)
    rec["free_mb_end"] = round(free_mb())
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "logs" / f"speed_{a.model.replace(',', '+')}_{a.universe}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))


def cmd_synth(a):
    from .synth import write_synth
    p, _, _ = write_synth(DATA, a.universe, n_tickers=a.tickers, start=a.start, end=a.end, seed=a.seed)
    print(f"data/*_{a.universe}.parquet: {p['ticker'].nunique()}종목 {p['date'].nunique()}일 {len(p)}행")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dlsol")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("windows"); s.add_argument("--universe", default="u1"); s.set_defaults(f=cmd_windows)
    s = sub.add_parser("run")
    s.add_argument("--model", required=True, choices=list(KIND)); s.add_argument("--universe", default="u1")
    s.add_argument("--seeds", type=int, default=0, help="씨앗 수(0이면 모델 기본값)")
    s.add_argument("--date-stride", type=int, default=1); s.add_argument("--valid-stride", type=int, default=1)
    s.add_argument("--shuffle", action="store_true", help="정답 섞기 점검")
    s.add_argument("--windows", type=int, nargs="*", default=None); s.set_defaults(f=cmd_run)
    s = sub.add_parser("ens"); s.add_argument("--universe", default="u1"); s.set_defaults(f=cmd_ens)
    s = sub.add_parser("eval")
    s.add_argument("--model", required=True); s.add_argument("--universe", default="u1")
    s.add_argument("--n-trials", type=int, default=1); s.set_defaults(f=cmd_eval)
    s = sub.add_parser("speed")
    s.add_argument("--model", default="gru,patchtst"); s.add_argument("--universe", default="u1")
    s.add_argument("--window", type=int, default=0); s.add_argument("--batches", type=int, default=20); s.set_defaults(f=cmd_speed)
    s = sub.add_parser("synth")
    s.add_argument("--universe", default="syn"); s.add_argument("--tickers", type=int, default=150)
    s.add_argument("--start", default="2001-01-01"); s.add_argument("--end", default="2010-12-31")
    s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_synth)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
