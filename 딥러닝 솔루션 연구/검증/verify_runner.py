"""runner 누수 점검 (작업자 A, 3단계 추가). 모델 성적은 계산하지 않는다.

    py -3.12 검증/verify_runner.py     # → data/verify/runner_check.json, 화면 출력

1. 독립 기대값: 설계서 §5 + 작업로그 [매니저] 계약 보완으로 창마다 fit·valid·test 날짜를 따로 계산
   (학습 = 직전 8년, 끝 6거래일 퍼징, 검증 = 남은 날의 마지막 252일, 검증 앞 6일 퍼징, 나머지 = fit).
   정답 구간(t+1..t+6)이 다음 구간 시작 전에 끝나는지 달력 위치로 직접 센다.
2. 기록용 모델을 runner.run_model 에 넣어 모델이 받은 표(날짜·열·정답 결측)를 기록 → 기대값과 대조.
   seq(U1, 날짜 간격 1·5), tab(U2, 간격 1).
3. 실제 GRU(배치 2개만 학습)를 기록용 SeqStore 로 감싸, 학습·검증·예측 단계에서 꺼낸 창의 끝 날짜를 기록.
4. 특징 변환: ridge 의 rank_by_date 가 같은 날 안에서만 계산되는지, SeqStore 창이 t일 이후를 안 보는지
   (패널을 t일에서 자른 저장소와 비교 + 채널 독립 재계산).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from dlsol.data import DataSource  # noqa: E402
from dlsol.lock import run_lock  # noqa: E402
from dlsol.models.deep import SeqModel  # noqa: E402
from dlsol.models.tabular import rank_by_date  # noqa: E402
from dlsol.runner import run_model  # noqa: E402
from dlsol.seqstore import SeqStore  # noqa: E402

OUT = HERE.parent / "data" / "verify"
YEARS = list(range(2009, 2026, 2))


# ------------------------------------------------------------------ 1. 독립 기대값
def expected(cal):
    out = []
    for y in YEARS:
        tr = cal[(cal.year >= y - 8) & (cal.year <= y - 1)]
        usable = tr[:-6]
        valid = usable[-252:]
        fit = usable[:-(252 + 6)]
        test = cal[(cal.year >= y) & (cal.year <= y + 1)]
        out.append(dict(fit=fit, valid=valid, test=test))
    return out


def horizon_ok(cal, dates, next_start):
    """dates 의 정답 끝(t+6 거래일)이 next_start 보다 앞인지. 반환: (최대 t+6 날짜, 통과)."""
    pos = cal.get_indexer(dates)
    end = cal[np.minimum(pos + 6, len(cal) - 1)].max()
    return str(end.date()), bool(end < next_start)


# ------------------------------------------------------------------ 2. 기록용 모델
class Recorder:
    """fit/predict 에 들어온 표를 기록만 한다. 점수는 무작위(성적은 보지 않음)."""
    calls = []

    def __init__(self, seed):
        self.seed, self.info = seed, {}

    def fit(self, train, valid):
        Recorder.calls.append(dict(kind="fit", dates=np.unique(train["date"]), cols=list(train.columns),
                                   rows=len(train), y_nan=int(train["y5_rank"].isna().sum())))
        Recorder.calls.append(dict(kind="valid", dates=np.unique(valid["date"]), cols=list(valid.columns),
                                   rows=len(valid), y_nan=int(valid["y5_rank"].isna().sum())))

    def predict(self, df):
        Recorder.calls.append(dict(kind="predict", dates=np.unique(df["date"]), cols=list(df.columns), rows=len(df)))
        return np.random.default_rng(0).standard_normal(len(df))


def check_runner(u, kind, stride):
    src = DataSource(u, kind)
    cal = src.calendar
    exp = expected(cal)
    Recorder.calls = []
    tag = f"rec_{kind}_s{stride}"
    run_model(tag, src, Recorder, seeds=(0,), date_stride=stride, out_dir=OUT / "runner_out", log=lambda s: None)
    calls = Recorder.calls
    rows = []
    for w, e in enumerate(exp):
        fit, valid, pred_test, pred_sub = calls[4 * w], calls[4 * w + 1], calls[4 * w + 2], calls[4 * w + 3]
        assert (fit["kind"], valid["kind"], pred_test["kind"], pred_sub["kind"]) == ("fit", "valid", "predict", "predict")
        fd, vd, td = (pd.DatetimeIndex(c["dates"]) for c in (fit, valid, pred_test))
        sd = pd.DatetimeIndex(pred_sub["dates"])
        exp_fit = e["fit"][::stride]
        h_fit = horizon_ok(cal, fd, e["valid"][0])
        h_val = horizon_ok(cal, vd, e["test"][0])
        rows.append(dict(
            window=w, fit_dates=len(fd), fit_exp=len(exp_fit), fit_same=bool(fd.equals(exp_fit)),
            fit_range=f"{fd[0].date()}~{fd[-1].date()}", fit_rows=fit["rows"], fit_y_nan=fit["y_nan"],
            valid_same=bool(vd.equals(e["valid"])), valid_range=f"{vd[0].date()}~{vd[-1].date()}",
            valid_y_nan=valid["y_nan"],
            test_same=bool(td.equals(e["test"])), test_range=f"{td[0].date()}~{td[-1].date()}",
            fit_label_end=h_fit[0], fit_label_before_valid=h_fit[1],
            valid_label_end=h_val[0], valid_label_before_test=h_val[1],
            overlap_fit_valid=int(len(fd.intersection(vd))), overlap_fit_test=int(len(fd.intersection(td))),
            overlap_valid_test=int(len(vd.intersection(td))),
            sub_in_fit=bool(sd.isin(fd).all()),
            fit_stride_in_range=bool(fd.min() >= e["fit"][0] and fd.max() <= e["fit"][-1]),
            predict_cols=[c for c in pred_test["cols"] if not c.startswith("f_")]))
    return rows


# ------------------------------------------------------------------ 3. GRU 실제 학습 경로
class RecStore:
    """SeqStore 를 감싸 gather 로 꺼낸 창의 끝 날짜를 단계별로 기록."""

    def __init__(self, store):
        self.s, self.phase, self.log = store, None, {}

    def locate(self, df):
        return self.s.locate(df)

    def gather(self, g):
        d = self.s.lookup["date"].to_numpy()[np.asarray(g)]
        self.log.setdefault(self.phase, set()).update(pd.DatetimeIndex(d))
        return self.s.gather(g)


class GRURec(SeqModel):
    def fit(self, train, valid):
        self.store.phase = "fit+valid"     # 학습 배치와 검증 IC 가 한 함수 안에서 섞인다 → 아래에서 날짜로 가름
        super().fit(train, valid)
        self.store.phase = None

    def predict(self, df):
        self.store.phase = f"predict@{pd.Timestamp(df['date'].min()).date()}"
        out = super().predict(df)
        self.store.phase = None
        return out


def check_gru(stride, windows):
    src = DataSource("u1", "seq")
    cal = src.calendar
    exp = expected(cal)
    rs = RecStore(src.seqstore)
    res = []
    for w in windows:
        rs.log = {}
        make = lambda seed: GRURec("gru", rs, seed, max_epochs=1, max_batches=2)
        run_model(f"gru_rec_s{stride}_w{w}", src, make, seeds=(0,), date_stride=stride,
                  out_dir=OUT / "runner_out", only_windows=[w], log=lambda s: None)
        e = exp[w]
        fv = pd.DatetimeIndex(sorted(rs.log["fit+valid"]))
        in_fit, in_valid = fv.isin(e["fit"]), fv.isin(e["valid"])
        pred = {k: pd.DatetimeIndex(sorted(v)) for k, v in rs.log.items() if k.startswith("predict")}
        ptest = [v for v in pred.values() if v.min() >= e["test"][0]]
        psub = [v for v in pred.values() if v.min() < e["test"][0]]
        res.append(dict(window=w, stride=stride,
                        fitvalid_dates=len(fv), outside_fit_and_valid=int((~in_fit & ~in_valid).sum()),
                        fit_part_dates=int(in_fit.sum()), fit_part_subset_of_strided=bool(fv[in_fit].isin(e["fit"][::stride]).all()),
                        valid_part_dates=int(in_valid.sum()), fitvalid_max=str(fv.max().date()),
                        predict_test_dates=int(len(ptest[0])) if ptest else 0,
                        predict_test_within_test=bool(ptest and ptest[0].isin(e["test"]).all()),
                        predict_sub_within_fit=bool(psub and psub[0].isin(e["fit"]).all())))
    return res


# ------------------------------------------------------------------ 4. 특징 변환
def check_transforms():
    out = {}
    # ridge 순위 변환: 날짜를 섞은 표 전체로 한 번 vs 날짜별로 따로 → 같아야 하고, 다른 날 값을 바꿔도 불변
    src = DataSource("u2", "tab")
    f = src.frame("2015-01-01", "2015-03-31")
    cols = [c for c in f.columns if c.startswith("f_")]
    whole = rank_by_date(f.sample(frac=1, random_state=0), cols)
    order = f.sample(frac=1, random_state=0)
    sep = np.zeros_like(whole)
    for d, idx in order.reset_index(drop=True).groupby("date").indices.items():
        sep[idx] = rank_by_date(order.iloc[idx], cols)
    f2 = order.copy()
    later = f2["date"] > f2["date"].min()
    f2.loc[later, cols] = f2.loc[later, cols] * 3 + 7
    first = (order["date"] == order["date"].min()).to_numpy()
    out["ridge_rank_whole_eq_per_date"] = float(np.abs(whole - sep).max())
    out["ridge_rank_first_day_unchanged_after_future_edit"] = float(np.abs(rank_by_date(f2, cols)[first] - whole[first]).max())
    # SeqStore: 자른 패널로 만든 저장소와 같은 창 / 채널 독립 재계산
    panel = DataSource("u1", "seq").panel
    full = SeqStore(panel)
    rng = np.random.default_rng(0)
    cuts = ["2008-12-22", "2016-07-05", "2020-03-16", "2026-12-18"]
    diffs, indep = [], []
    for t in cuts:
        t = pd.Timestamp(t)
        keys = panel.loc[panel["date"] == t, ["date", "ticker"]].sample(n=20, random_state=0)
        a = full.gather(full.locate(keys))
        cut = SeqStore(panel[panel["date"] <= t])
        b = cut.gather(cut.locate(keys))
        diffs.append(float(np.abs(a - b).max()))
        # 독립 재계산(설계서 계약 보완의 채널 정의)
        for _, k in keys.head(5).iterrows():
            p = panel[(panel["ticker"] == k["ticker"]) & (panel["date"] <= t)].tail(61)
            c, o, h, l, v = (p[x].to_numpy() for x in ("close", "open", "high", "low", "volume"))
            r = np.log(c[1:] / c[:-1]) / 0.02
            c, o, h, l, v = c[1:], o[1:], h[1:], l[1:], v[1:]
            lv = np.where(v > 0, np.log1p(v), np.nan)
            vv = np.nan_to_num(lv - np.nanmean(lv), nan=0.0)
            X = np.stack([r, np.log(h / c) / 0.02, np.log(l / c) / 0.02, np.log(o / c) / 0.02, vv,
                          np.log(c / c[-1]) / 0.1], 1).clip(-10, 10)
            g = full.locate(pd.DataFrame({"date": [t], "ticker": [k["ticker"]]}))
            indep.append(float(np.abs(full.gather(g)[0] - X).max()))
    out["seqstore_truncation_max_diff"] = max(diffs)
    out["seqstore_indep_channels_max_diff"] = max(indep)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(OUT / "runner_out", ignore_errors=True)   # 남은 조각이 있으면 runner 가 건너뛰어 기록이 비므로
    res = {}
    with run_lock("A", "runner 누수 점검(기록용 모델, 성적 계산 없음)"):
        for u, kind, s in (("u1", "seq", 1), ("u1", "seq", 5), ("u2", "tab", 1)):
            r = check_runner(u, kind, s)
            res[f"runner_{u}_{kind}_s{s}"] = r
            bad = [x["window"] for x in r if not (x["fit_same"] and x["valid_same"] and x["test_same"]
                   and x["fit_label_before_valid"] and x["valid_label_before_test"] and x["sub_in_fit"]
                   and x["fit_y_nan"] == 0 and x["valid_y_nan"] == 0 and x["overlap_fit_valid"] == 0
                   and x["overlap_fit_test"] == 0 and x["overlap_valid_test"] == 0)]
            print(f"runner {u} {kind} stride{s}: 창 {len(r)}, 문제 창 {bad}, 예측 입력의 f_ 아닌 열 {r[0]['predict_cols']}", flush=True)
            for x in r:
                print("  ", {k: x[k] for k in ("window", "fit_dates", "fit_exp", "fit_range", "valid_range", "test_range",
                                               "fit_label_end", "valid_label_end")}, flush=True)
        g = check_gru(1, [0, 8]) + check_gru(5, [0, 8])
        res["gru"] = g
        for x in g:
            print("gru", x, flush=True)
        t = check_transforms()
        res["transforms"] = t
        print("변환", t, flush=True)
    (OUT / "runner_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
