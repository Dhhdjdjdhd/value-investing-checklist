"""표 모델: ridge, lgb (설계서 4절). 입력은 Alpha158 특징 f_*, 목표는 y5_rank.

ridge: 특징을 같은 날 종목 간 순위 [-0.5, 0.5] 로 바꾼 뒤(결측은 0 = 가운데) Ridge(alpha=1).
lgb  : 특징 그대로(결측은 LightGBM 이 처리). qlib 벤치마크
       `_refs/qlib/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml` 의 값
       (loss mse, colsample_bytree 0.8879, subsample 0.8789, lambda_l1 205.6999, lambda_l2 580.9768,
       max_depth 8, num_leaves 210)을 따르되 설계서대로 나무 300, 학습률 0.05, 잎 최소 1000.
       qlib 원본은 학습률 0.2 에 검증 조기 종료를 쓰지만 여기서는 나무 수를 300 으로 고정한다(검증 구간 미사용).
       원본처럼 bagging_freq 를 주지 않으므로 subsample 은 실제로는 작동하지 않는다(qlib 과 같은 동작).
출처: 3차 연구 `차트 아록리즘 분석/src/ml_walkforward.py` fit_predict (lightgbm 4.7.0 은 이 PC 에서
set_label 접근 위반이 있어 4.6.0 유지, 정답은 float64 로 넘긴다).
"""
import numpy as np
from scipy.stats import rankdata

from ..data import feature_cols

LGB_PARAMS = dict(objective="regression", n_estimators=300, learning_rate=0.05, min_child_samples=1000,
                  colsample_bytree=0.8879, subsample=0.8789, reg_alpha=205.6999, reg_lambda=580.9768,
                  max_depth=8, num_leaves=210)
RIDGE_ALPHA = 1.0


def rank_by_date(df, cols):
    """특징을 날짜별 순위 [-0.5, 0.5] 로(float32). 결측·종목 1개인 날은 0. df 는 날짜순이 아니어도 된다."""
    X = df[cols].to_numpy("float32")
    out = np.zeros_like(X)
    for idx in df.groupby("date").indices.values():
        x = X[idx]
        n = (~np.isnan(x)).sum(axis=0)
        r = rankdata(x, axis=0, nan_policy="omit")
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (r - 1) / (n - 1) - 0.5
        out[idx] = np.where(np.isfinite(z), z, 0.0)
    return out


class RidgeModel:
    name, kind = "ridge", "tab"

    def __init__(self, seed=0, alpha=RIDGE_ALPHA):
        self.alpha, self.info = alpha, {}

    def fit(self, train, valid=None):
        from sklearn.linear_model import Ridge
        self.cols = feature_cols(train)
        self.m = Ridge(alpha=self.alpha).fit(rank_by_date(train, self.cols), train["y5_rank"].to_numpy("float64"))

    def predict(self, df):
        if len(df) == 0:
            return np.empty(0)
        return self.m.predict(rank_by_date(df, self.cols))


class LGBModel:
    name, kind = "lgb", "tab"

    def __init__(self, seed=0, **over):
        self.params = {**LGB_PARAMS, **over}
        self.seed, self.info = seed, {}

    def fit(self, train, valid=None):
        import lightgbm as lgb
        self.cols = feature_cols(train)
        self.m = lgb.LGBMRegressor(**self.params, random_state=self.seed, n_jobs=2, verbose=-1)
        self.m.fit(train[self.cols].to_numpy("float32"), train["y5_rank"].to_numpy("float64"))

    def predict(self, df):
        if len(df) == 0:
            return np.empty(0)
        return self.m.predict(df[self.cols].to_numpy("float32"))
