"""features.py 시험: 절단 불변, 정답이 미래 가격만 쓰는지, (date, ticker) 유일성, qlib 식과의 일치.

실행: py -3.12 -m pytest tests/test_features.py -q
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dlsol import features as F

DATA = Path(__file__).resolve().parents[1] / "data"


def synth(n_days=260, n_tk=7, seed=0):
    """합성 패널: 늦게 상장한 종목, 거래량 0 인 날, 고가=저가인 날, 같은 종가가 이어지는 구간을 넣는다."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    rows = []
    for k in range(n_tk):
        start = 0 if k < n_tk - 2 else 40 * (k - n_tk + 3)          # 뒤 두 종목은 늦게 시작
        m = n_days - start
        c = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, m)))
        if k == 1:
            c[100:108] = c[100]                                       # 종가가 그대로인 구간
        o = c * np.exp(rng.normal(0, 0.01, m))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.01, m)))
        l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.01, m)))
        v = rng.lognormal(13, 0.5, m).round()
        if k == 2:
            v[[30, 31, 150]] = 0
            o[150] = h[150] = l[150] = c[150]
        rows.append(pd.DataFrame({"date": dates[start:], "ticker": f"T{k}", "open": o, "high": h, "low": l,
                                  "close": c, "volume": v}))
    return pd.concat(rows).sort_values(["date", "ticker"]).reset_index(drop=True)


def same(a, b, cols):
    assert len(a) == len(b)
    assert (a[["date", "ticker"]].to_numpy() == b[["date", "ticker"]].to_numpy()).all()
    np.testing.assert_array_equal(a[cols].to_numpy(), b[cols].to_numpy())   # NaN 위치까지 완전히 같아야 함


@pytest.fixture(scope="module")
def panel():
    return synth()


@pytest.fixture(scope="module")
def feat(panel):
    return F.alpha158(panel)


# ------------------------------------------------------------------ 모양
def test_shape_and_keys(panel, feat):
    assert list(feat.columns) == ["date", "ticker"] + F.FEATURE_NAMES and len(F.FEATURE_NAMES) == 157
    assert len(set(F.FEATURE_NAMES)) == 157
    assert len(feat) == len(panel)                                   # 패널 행마다 한 줄
    assert not feat.duplicated(["date", "ticker"]).any()
    assert feat["date"].is_monotonic_increasing
    assert (feat[F.FEATURE_NAMES].dtypes == "float32").all()
    assert np.isfinite(feat[F.FEATURE_NAMES].to_numpy()[~feat[F.FEATURE_NAMES].isna().to_numpy()]).all()
    lab = F.make_labels(panel)
    assert len(lab) == len(panel) and not lab.duplicated(["date", "ticker"]).any()
    assert (lab[["date", "ticker"]].to_numpy() == feat[["date", "ticker"]].to_numpy()).all()


def test_warmup_nan(panel, feat):
    """창이 다 차기 전에는 NaN, 다 찬 뒤에는 값이 있다(종목의 행 기준)."""
    pos = feat.groupby("ticker").cumcount()
    assert feat.loc[pos < 4, "f_MA5"].isna().all() and feat.loc[pos >= 4, "f_MA5"].notna().all()
    assert feat.loc[pos < 60, "f_ROC60"].isna().all() and feat.loc[pos >= 60, "f_ROC60"].notna().all()
    assert feat.loc[pos < 5, "f_CNTP5"].isna().all() and feat.loc[pos >= 5, "f_CNTP5"].notna().all()
    assert feat.loc[pos >= 60, "f_KMID"].notna().all()
    full = feat[pos >= 60].drop(columns=["date", "ticker"]).isna().mean()
    assert full.drop([c for c in full.index if "RSQR" in c or "COR" in c or "VMA" in c or "VSTD" in c]).max() == 0


# ------------------------------------------------------------------ 미래 정보 차단
@pytest.mark.parametrize("cut", [70, 131, 200, 259])
def test_truncation_invariance(panel, feat, cut):
    """t일 이후 데이터를 지워도 t일까지의 특징이 완전히 같다."""
    t = np.sort(panel["date"].unique())[cut]
    part = F.alpha158(panel[panel["date"] <= t])
    same(part, feat[feat["date"] <= t].reset_index(drop=True), F.FEATURE_NAMES)


def test_future_perturbation_invariance(panel, feat):
    """t일 이후 가격·거래량을 아무렇게나 바꿔도 t일까지의 특징이 같다. t일 다음 날 특징은 달라져야 한다(시험이 살아 있는지)."""
    rng = np.random.default_rng(1)
    days = np.sort(panel["date"].unique())
    t = days[150]
    q = panel.copy()
    m = q["date"] > t
    q.loc[m, ["open", "high", "low", "close", "volume"]] *= rng.uniform(0.5, 2.0, (int(m.sum()), 5))
    f2 = F.alpha158(q)
    same(f2[f2["date"] <= t].reset_index(drop=True), feat[feat["date"] <= t].reset_index(drop=True), F.FEATURE_NAMES)
    a, b = f2[f2["date"] == days[151]], feat[feat["date"] == days[151]]
    assert not np.allclose(a["f_ROC5"].to_numpy(), b["f_ROC5"].to_numpy(), equal_nan=True)


def test_range_call_equals_full(panel, feat):
    """날짜 범위를 나눠 계산해도 한 번에 계산한 것과 완전히 같다."""
    days = np.sort(panel["date"].unique())
    parts = [F.alpha158(panel, start=days[a], end=days[min(b, len(days)) - 1]) for a, b in
             [(0, 37), (37, 38), (38, 190), (190, 260)]]
    same(pd.concat(parts).reset_index(drop=True), feat, F.FEATURE_NAMES)


def test_label_formula_and_future_only(panel):
    lab = F.make_labels(panel)
    days = np.sort(panel["date"].unique())
    wide = panel.pivot(index="date", columns="ticker", values="close")
    t = 120
    for tk in ["T0", "T3"]:
        got = lab[(lab["date"] == days[t]) & (lab["ticker"] == tk)]["y5"].iloc[0]
        assert got == pytest.approx(wide[tk].iloc[t + 6] / wide[tk].iloc[t + 1] - 1, rel=1e-12)
    # t+1, t+6 이외 날짜의 가격을 전부 바꿔도 y5[t] 는 같다 (t일 이전 가격과 무관)
    q = panel.copy()
    keep = q["date"].isin([days[t + 1], days[t + 6]])
    q.loc[~keep, "close"] *= 3.7
    lab2 = F.make_labels(q)
    a = lab[lab["date"] == days[t]]["y5"].to_numpy()
    np.testing.assert_allclose(lab2[lab2["date"] == days[t]]["y5"].to_numpy(), a, rtol=1e-12)
    # t+1 종가를 바꾸면 달라진다
    q = panel.copy()
    q.loc[q["date"] == days[t + 1], "close"] *= 1.1
    assert not np.allclose(F.make_labels(q).query("date == @days[@t]")["y5"].to_numpy(), a)
    # t일까지의 데이터만으로는 정답을 만들 수 없다
    cut = F.make_labels(panel[panel["date"] <= days[t]])
    assert cut[cut["date"] > days[t - 6]]["y5"].isna().all()
    assert cut[cut["date"] == days[t - 6]]["y5"].notna().all()


def test_label_rank(panel):
    lab = F.make_labels(panel)
    days = np.sort(panel["date"].unique())
    assert lab[lab["date"] > days[-7]][["y5", "y5_rank"]].isna().all().all()      # 마지막 6거래일
    ok = lab.dropna(subset=["y5"])
    assert ok["y5_rank"].notna().all() and ok["y5_rank"].between(-0.5, 0.5).all()
    g = ok.groupby("date")["y5_rank"]
    assert np.allclose(g.mean(), 0) and (g.max() == 0.5).all() and (g.min() == -0.5).all()
    one = ok[ok["date"] == days[100]].sort_values("y5")
    assert one["y5_rank"].is_monotonic_increasing
    assert (lab["y5"].isna() == lab["y5_rank"].isna()).all()


# ------------------------------------------------------------------ qlib 식과 일치 (pandas 로 따로 계산)
def test_matches_qlib_expressions(panel, feat):
    tk = "T2"                                                          # 거래량 0, 고가=저가인 날이 있는 종목
    p = panel[panel["ticker"] == tk].reset_index(drop=True)
    f = feat[feat["ticker"] == tk].reset_index(drop=True)
    o, h, l, c, v = (p[k] for k in ["open", "high", "low", "close", "volume"])
    c1, v1 = c.shift(1), v.shift(1)
    R = lambda s, d: s.rolling(d, min_periods=d)
    x = np.arange(1, 21.0)

    def reg(w):
        b, a = np.polyfit(x, w, 1)
        fit = a + b * x
        return b, 1 - ((w - fit) ** 2).sum() / ((w - w.mean()) ** 2).sum(), w[-1] - fit[-1]

    exp = {
        "f_KMID": (c - o) / o, "f_KLEN": (h - l) / o, "f_KUP": (h - np.maximum(o, c)) / o,
        "f_KLOW2": (np.minimum(o, c) - l) / (h - l + 1e-12), "f_KSFT2": (2 * c - h - l) / (h - l + 1e-12),
        "f_OPEN0": o / c, "f_HIGH0": h / c, "f_LOW0": l / c,
        "f_ROC10": c.shift(10) / c, "f_MA20": R(c, 20).mean() / c, "f_STD20": R(c, 20).std() / c,
        "f_BETA20": R(c, 20).apply(lambda w: reg(w)[0], raw=True) / c,
        "f_RSQR20": R(c, 20).apply(lambda w: reg(w)[1], raw=True),
        "f_RESI20": R(c, 20).apply(lambda w: reg(w)[2], raw=True) / c,
        "f_MAX30": R(h, 30).max() / c, "f_MIN30": R(l, 30).min() / c,
        "f_QTLU20": R(c, 20).quantile(0.8) / c, "f_QTLD60": R(c, 60).quantile(0.2) / c,
        "f_RANK20": R(c, 20).rank(pct=True),
        "f_RSV10": (c - R(l, 10).min()) / (R(h, 10).max() - R(l, 10).min() + 1e-12),
        "f_IMAX20": R(h, 20).apply(lambda w: w.argmax() + 1, raw=True) / 20,
        "f_IMXD10": (R(h, 10).apply(lambda w: w.argmax() + 1, raw=True)
                     - R(l, 10).apply(lambda w: w.argmin() + 1, raw=True)) / 10,
        "f_CORR20": R(c, 20).corr(np.log(v + 1)),
        "f_CORD60": R(c / c1, 60).corr(np.log(v / v1 + 1)),
        "f_CNTP10": R((c > c1).astype(float).where(c1.notna()), 10).mean(),
        "f_CNTD10": R((c > c1).astype(float).where(c1.notna()), 10).mean()
                    - R((c < c1).astype(float).where(c1.notna()), 10).mean(),
        "f_SUMP5": R((c - c1).clip(lower=0), 5).sum() / (R((c - c1).abs(), 5).sum() + 1e-12),
        "f_SUMD20": (R((c - c1).clip(lower=0), 20).sum() - R((c1 - c).clip(lower=0), 20).sum())
                    / (R((c - c1).abs(), 20).sum() + 1e-12),
        "f_VMA5": (R(v, 5).mean() / (v + 1e-12)).where(v > 0),
        "f_VSTD10": (R(v, 10).std() / (v + 1e-12)).where(v > 0),
        "f_WVMA20": R((c / c1 - 1).abs() * v, 20).std() / (R((c / c1 - 1).abs() * v, 20).mean() + 1e-12),
        "f_VSUMN10": R((v1 - v).clip(lower=0), 10).sum() / (R((v - v1).abs(), 10).sum() + 1e-12),
    }
    for name, e in exp.items():
        e = e.replace([np.inf, -np.inf], np.nan).to_numpy("float64")
        g = f[name].to_numpy("float64")
        assert (np.isnan(e) == np.isnan(g)).all(), name
        np.testing.assert_allclose(g, e, rtol=2e-4, atol=2e-6, equal_nan=True, err_msg=name)


def test_flat_window_is_nan(panel, feat):
    """종가가 변하지 않는 창에서는 RSQR·CORR 이 NaN (0 으로 나누기 방지, qlib 과 같은 규칙)."""
    days = np.sort(panel["date"].unique())
    r = feat[(feat["ticker"] == "T1") & (feat["date"] == days[105])].iloc[0]
    assert np.isnan(r["f_RSQR5"]) and np.isnan(r["f_CORR5"]) and r["f_STD5"] == 0


# ------------------------------------------------------------------ make_seq (SeqStore 를 감싼 것)
def test_make_seq_wrapper(panel):
    days = np.sort(panel["date"].unique())
    X, idx = F.make_seq(panel, L=60, start=days[100], end=days[140])
    assert X.dtype == np.float32 and X.shape[1:] == (60, 6) and len(idx) == len(X)
    assert idx["date"].between(days[100], days[140]).all() and not idx.duplicated().any()
    X2, idx2 = F.make_seq(panel[panel["date"] <= days[140]], L=60, start=days[100])
    a = idx.assign(i=range(len(idx))).merge(idx2.assign(j=range(len(idx2))), on=["date", "ticker"])
    assert len(a) == len(idx)
    np.testing.assert_array_equal(X[a["i"]], X2[a["j"]])              # 절단 불변


# ------------------------------------------------------------------ 실제 파일 (있을 때만)
@pytest.mark.parametrize("u", ["u1", "u2", "u3"])
def test_real_files(u):
    paths = [DATA / f"{k}_{u}.parquet" for k in ("panel", "feat", "label")]
    if not all(p.exists() for p in paths):
        pytest.skip("데이터 파일 없음")
    panel = pd.read_parquet(paths[0])
    keys = pd.read_parquet(paths[1], columns=["date", "ticker"])
    lab = pd.read_parquet(paths[2])
    for d in (panel, keys, lab):
        assert not d.duplicated(["date", "ticker"]).any() and d["date"].is_monotonic_increasing
    assert len(keys) == len(panel) == len(lab)
    assert (keys.to_numpy() == panel[["date", "ticker"]].to_numpy()).all()
    assert (lab[["date", "ticker"]].to_numpy() == keys.to_numpy()).all()
    # 저장된 특징 = 그 날짜까지만 남긴 패널로 다시 계산한 특징 (실제 데이터의 절단 불변)
    days = np.sort(panel["date"].unique())
    tks = sorted(panel["ticker"].unique())[::12]
    sub = panel[panel["ticker"].isin(tks)]
    for t in (days[700], days[3500], days[-1]):
        got = pd.read_parquet(paths[1], filters=[("date", "==", pd.Timestamp(t))])
        got = got[got["ticker"].isin(tks)].sort_values("ticker").reset_index(drop=True)
        again = F.alpha158(sub[sub["date"] <= t], start=t, end=t)
        same(again, got, F.FEATURE_NAMES)
    # 저장된 정답 = 정의식
    w = sub.pivot(index="date", columns="ticker", values="close")
    y = (w.shift(-6) / w.shift(-1) - 1).stack().rename("y").reset_index()
    m = lab.merge(y, on=["date", "ticker"])
    np.testing.assert_allclose(m["y5"], m["y"], rtol=1e-10)
    assert lab[lab["date"] > days[-7]]["y5"].isna().all()
    assert lab.dropna()["y5_rank"].between(-0.5, 0.5).all()
