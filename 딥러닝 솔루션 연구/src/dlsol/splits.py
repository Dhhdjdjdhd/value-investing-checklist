"""워크포워드 창 만들기 (설계서 5절).

- 학습 8년 -> 테스트 2년, 2년씩 이동. 달력 연도 기준.
- 퍼징: 학습 구간의 마지막 6거래일을 버린다. y5[t] 는 close[t+6] 까지 쓰므로,
  남은 마지막 학습일의 정답은 테스트 시작 전날에 끝난다.
- 조기 종료용 검증: 퍼징 뒤 남은 학습 날짜의 마지막 252거래일. 그 앞 6거래일도 버린다.
- 테스트 시작 연도는 anchor_year(2019)와 홀짝이 같게 잡는다. 그래야 2018/2019 경계에
  걸치는 창이 없고, 창 하나가 개발 구간 또는 확인 구간 한쪽에만 속한다.

출처: 3차 연구 `차트 아록리즘 분석/src/ml_walkforward.py` 의 train_rows(퍼징 + 자동 점검)와
`lab_core.split_val` 의 생각을 옮겨 썼다. 그때는 퍼징이 H+5 였고 여기서는 설계서대로 6이다.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRAIN_YEARS = 8
TEST_YEARS = 2
STEP_YEARS = 2
PURGE = 6          # y5 = close[t+6]/close[t+1]-1 이므로 6거래일
VALID_DAYS = 252
ANCHOR_YEAR = 2019  # 확인 구간의 첫 테스트 연도
DEV_LAST_YEAR = 2018
FIRST_TEST_YEAR = 2009


@dataclass(frozen=True)
class Window:
    number: int
    phase: str                     # "dev" | "confirm" | "straddle"
    test_year: int                 # 테스트 첫 연도
    fit_dates: pd.DatetimeIndex    # 가중치 학습에 쓰는 날짜
    valid_dates: pd.DatetimeIndex  # 조기 종료용 검증 날짜
    test_dates: pd.DatetimeIndex

    def describe(self):
        f, v, t = self.fit_dates, self.valid_dates, self.test_dates
        return (f"창{self.number} [{self.phase}] 학습 {f[0].date()}~{f[-1].date()}({len(f)}일) "
                f"검증 {v[0].date()}~{v[-1].date()}({len(v)}일) 테스트 {t[0].date()}~{t[-1].date()}({len(t)}일)")


def calendar_of(dates):
    """날짜 열 -> 중복 없는 오름차순 거래일 달력(datetime64[ns])."""
    return pd.DatetimeIndex(pd.to_datetime(np.unique(np.asarray(dates)))).astype("datetime64[ns]")


def phase_of_year(first_test_year, test_years=TEST_YEARS, dev_last_year=DEV_LAST_YEAR):
    if first_test_year + test_years - 1 <= dev_last_year:
        return "dev"
    if first_test_year > dev_last_year:
        return "confirm"
    return "straddle"


def phase_of_dates(dates, dev_last_year=DEV_LAST_YEAR):
    """날짜마다 'dev'(<=2018) / 'confirm'(>=2019)."""
    y = pd.DatetimeIndex(dates).year
    return np.where(y <= dev_last_year, "dev", "confirm")


def make_windows(dates, train_years=TRAIN_YEARS, test_years=TEST_YEARS, step_years=STEP_YEARS,
                 purge=PURGE, valid_days=VALID_DAYS, anchor_year=ANCHOR_YEAR, first_test_year=FIRST_TEST_YEAR):
    """거래일 달력 -> Window 목록.

    학습 첫 연도는 1월부터 데이터가 있는 연도여야 한다(중간에 시작한 해는 학습 연도로 치지 않는다).
    마지막 창의 테스트는 데이터가 끝나는 곳까지(2년이 안 될 수 있다).
    """
    cal = calendar_of(dates)
    years = cal.year.to_numpy()
    first_full = cal[0].year if cal[0].month == 1 else cal[0].year + 1
    y = max(first_full + train_years, first_test_year)  # 데이터가 더 일찍 시작해도 첫 테스트는 2009(매니저 확정)
    while (y - anchor_year) % step_years:
        y += 1
    out = []
    while y <= cal[-1].year:
        train = cal[(years >= y - train_years) & (years <= y - 1)]
        test = cal[(years >= y) & (years <= y + test_years - 1)]
        if len(train) <= valid_days + 2 * purge or len(test) == 0:
            raise ValueError(f"테스트 {y}년 창을 만들 날짜가 모자람(학습 {len(train)}일)")
        usable = train[:-purge]
        valid = usable[-valid_days:]
        fit = usable[:-(valid_days + purge)]
        w = Window(len(out), phase_of_year(y, test_years), y, fit, valid, test)
        check_window(w, cal, purge)
        out.append(w)
        y += step_years
    return out


def rebalance_dates(dates, hold=5, **kw):
    """표준 재조정(신호) 날짜: 모든 창의 테스트 날짜를 이어 붙여 hold 거래일마다 하나.

    창 경계에서 다시 세지 않고 첫 테스트일부터 끝까지 이어서 센다. 주 1회만 예측하는 모델(Kronos)과
    일별 모델을 같은 날짜로 비교할 때 이 목록을 쓴다.
    """
    test = np.concatenate([w.test_dates.values for w in make_windows(dates, **kw)])
    return pd.DatetimeIndex(test)[::hold]


def check_window(w, cal, purge=PURGE):
    """미래 정보 차단 자동 점검: 정답 구간(t+1..t+purge)이 다음 구간 시작 전에 끝나는지."""
    pos = lambda d: int(cal.searchsorted(d))
    assert pos(w.fit_dates[-1]) + purge < pos(w.valid_dates[0]), "퍼징 실패: 학습 정답이 검증 구간과 겹침"
    assert pos(w.valid_dates[-1]) + purge < pos(w.test_dates[0]), "퍼징 실패: 검증 정답이 테스트 구간과 겹침"
    assert w.fit_dates[-1] < w.valid_dates[0] < w.valid_dates[-1] < w.test_dates[0]
