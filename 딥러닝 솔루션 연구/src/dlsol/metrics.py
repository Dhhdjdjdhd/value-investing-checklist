"""예측력·성과 지표 (설계서 5·6절).

- ic_by_date: 날짜별 순위 IC(스피어만) = 같은 날 예측 순위와 정답 순위의 상관.
- clustered_t: IC 평균의 t. 날짜 단위 표본, 연도 군집 표준오차(같은 해 안의 IC 는 서로 상관이 있다고 본다).
- perf_stats: CAGR·변동성·Sharpe·MDD (연 252일, 무위험 0).
- bootstrap_sharpe_prob: 기준선 대비 Sharpe 우위 확률(짝지은 원형 블록 부트스트랩).
- deflated_sharpe: 시도 횟수를 반영한 Sharpe (Bailey & López de Prado 2014).
"""
import numpy as np
import pandas as pd
from scipy import stats as st

ANN = 252
EULER = 0.5772156649015329


def ic_by_date(df, pred="pred", y="y5", min_n=5):
    """df(date, pred, y) -> 날짜 색인 IC Series. 종목이 min_n 미만이거나 한쪽이 상수인 날은 뺀다."""
    d = df[["date", pred, y]].dropna()
    g = d.groupby("date")
    a = g[pred].rank()
    b = g[y].rank()
    t = pd.DataFrame({"date": d["date"].to_numpy(), "a": a.to_numpy(), "b": b.to_numpy()})
    t["ab"], t["aa"], t["bb"] = t.a * t.b, t.a * t.a, t.b * t.b
    m = t.groupby("date").agg(n=("a", "size"), a=("a", "mean"), b=("b", "mean"),
                              ab=("ab", "mean"), aa=("aa", "mean"), bb=("bb", "mean"))
    va, vb = m.aa - m.a ** 2, m.bb - m.b ** 2
    ok = (m.n >= min_n) & (va > 1e-12) & (vb > 1e-12)
    ic = ((m.ab - m.a * m.b) / np.sqrt(va * vb))[ok]
    ic.name = "ic"
    return ic


def mean_ic(df, pred="pred", y="y5"):
    ic = ic_by_date(df, pred, y)
    return float(ic.mean()) if len(ic) else float("nan")


def clustered_t(ic, clusters=None):
    """IC 평균의 t (군집 표준오차). clusters 기본값은 날짜의 연도.

    Var(평균) = G/(G-1) × Σ_g (Σ_{i∈g} e_i)² / N²,  e_i = ic_i − 평균.
    """
    x = np.asarray(ic, dtype="float64")
    if clusters is None:
        clusters = pd.DatetimeIndex(ic.index).year
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    s = pd.Series(e).groupby(np.asarray(clusters)).sum()
    G = len(s)
    if G < 2:
        return float("nan")
    var = G / (G - 1) * float((s ** 2).sum()) / n ** 2
    return float(x.mean() / np.sqrt(var)) if var > 0 else float("nan")


def nonoverlap_t(ic, step=5):
    """참고용: step 일마다 하나씩만 뽑은 IC 의 단순 t (정답 구간이 겹치지 않게)."""
    x = np.asarray(ic, dtype="float64")[::step]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def yearly_ic(ic):
    return ic.groupby(pd.DatetimeIndex(ic.index).year).mean()


def overfit_ratio(train_ic, test_ic):
    """과최적화 배율 = 학습 IC ÷ 테스트 IC. 테스트 IC 가 0 이하면 정의하지 않는다."""
    return float(train_ic / test_ic) if test_ic and test_ic > 0 else float("nan")


def sharpe(r):
    r = np.asarray(r, dtype="float64")
    s = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / s * np.sqrt(ANN)) if s > 0 else float("nan")


def perf_stats(r):
    r = np.asarray(r, dtype="float64")
    if len(r) == 0:
        return {"CAGR": np.nan, "vol": np.nan, "Sharpe": np.nan, "MDD": np.nan, "days": 0}
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0))  # 시작 자산 1도 고점으로 친다
    return {"CAGR": float(eq[-1] ** (ANN / len(r)) - 1),
            "vol": float(r.std(ddof=1) * np.sqrt(ANN)) if len(r) > 1 else np.nan,
            "Sharpe": sharpe(r), "MDD": float((eq / peak - 1).min()), "days": int(len(r))}


def bootstrap_sharpe_prob(r, base, block=20, n_boot=2000, seed=0):
    """P(Sharpe(r) > Sharpe(base)). 두 수익률을 같은 날짜 블록으로 함께 뽑는다(원형 블록).

    -> {"prob": 우위 확률, "diff": 실제 Sharpe 차, "lo"/"hi": 차이의 5%·95% 분위}
    """
    df = pd.concat([pd.Series(r), pd.Series(base)], axis=1, join="inner").dropna()
    a, b = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    T = len(a)
    if T < 2 * block:
        return {"prob": np.nan, "diff": np.nan, "lo": np.nan, "hi": np.nan}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    off = np.arange(block)
    diffs = []
    for i in range(0, n_boot, 250):
        m = min(250, n_boot - i)
        idx = ((rng.integers(0, T, (m, nb))[:, :, None] + off) % T).reshape(m, -1)[:, :T]
        xa, xb = a[idx], b[idx]
        sa = xa.mean(1) / xa.std(1, ddof=1)
        sb = xb.mean(1) / xb.std(1, ddof=1)
        diffs.append((sa - sb) * np.sqrt(ANN))
    d = np.concatenate(diffs)
    d = d[np.isfinite(d)]
    return {"prob": float((d > 0).mean()), "diff": sharpe(a) - sharpe(b),
            "lo": float(np.quantile(d, 0.05)), "hi": float(np.quantile(d, 0.95))}


def bootstrap_mean_ci(x, block=4, n_boot=2000, seed=0, q=(0.05, 0.95)):
    """평균의 블록 부트스트랩 구간(원형 블록). 군집 수가 적어 연도 군집 t 를 못 믿는 짧은 구간용.

    -> {"mean", "lo", "hi", "p_pos": 다시 뽑은 평균이 0 보다 큰 비율}
    """
    x = np.asarray(x, dtype="float64")
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 2 * block:
        return {"mean": float(x.mean()) if T else np.nan, "lo": np.nan, "hi": np.nan, "p_pos": np.nan}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    idx = ((rng.integers(0, T, (n_boot, nb))[:, :, None] + np.arange(block)) % T).reshape(n_boot, -1)[:, :T]
    m = x[idx].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(m, q[0])), "hi": float(np.quantile(m, q[1])),
            "p_pos": float((m > 0).mean())}


def deflated_sharpe(r, n_trials, trial_sharpes=None):
    """시도 횟수를 반영한 Sharpe: "여러 번 시도해 고른 최고 Sharpe" 를 넘을 확률(0~1).

    SR0 = sqrt(V) × [(1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N e))],  γ = 오일러 상수
    DSR = Φ( (SR − SR0)·sqrt(T−1) / sqrt(1 − skew·SR + (kurt−1)/4·SR²) )   (SR 은 하루 단위)
    V 는 시도들의 Sharpe 분산. trial_sharpes(연율)가 2개 이상이면 그 분산,
    없으면 "참 Sharpe 가 0 인 독립 시도" 의 표본 분산 1/(T−1) 을 쓴다.
    """
    r = np.asarray(r, dtype="float64")
    T = len(r)
    if T < 30 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    if trial_sharpes is not None and len(trial_sharpes) >= 2:
        V = float(np.var(np.asarray(trial_sharpes, dtype="float64") / np.sqrt(ANN), ddof=1))
    else:
        V = 1.0 / (T - 1)
    N = max(int(n_trials), 1)
    sr0 = 0.0 if N == 1 else np.sqrt(V) * ((1 - EULER) * st.norm.ppf(1 - 1 / N) + EULER * st.norm.ppf(1 - 1 / (N * np.e)))
    den = np.sqrt(max(1 - st.skew(r) * sr + (st.kurtosis(r, fisher=False) - 1) / 4 * sr ** 2, 1e-12))
    return float(st.norm.cdf((sr - sr0) * np.sqrt(T - 1) / den))
