"""창 분할 시험: 8년/2년/2년 이동, 퍼징 6거래일, 검증 구간, 개발/확인 표시."""
import numpy as np
import pandas as pd
import pytest

from dlsol.splits import make_windows, phase_of_dates

CAL = pd.bdate_range("2000-01-03", "2026-12-18")


@pytest.fixture(scope="module")
def wins():
    return make_windows(CAL)


def test_window_years_and_phases(wins):
    assert [w.test_year for w in wins] == [2009, 2011, 2013, 2015, 2017, 2019, 2021, 2023, 2025]
    assert [w.phase for w in wins] == ["dev"] * 5 + ["confirm"] * 4
    assert [w.number for w in wins] == list(range(9))
    for w in wins:
        assert w.fit_dates[0].year == w.test_year - 8          # 학습은 직전 8년
        assert w.valid_dates[-1].year == w.test_year - 1
        assert set(w.test_dates.year) <= {w.test_year, w.test_year + 1}
    assert wins[-1].test_dates[-1] == CAL[-1]                   # 마지막 창은 데이터 끝까지


def test_first_test_fixed_even_if_data_starts_earlier():
    w = make_windows(pd.bdate_range("1995-01-02", "2026-12-18"))
    assert w[0].test_year == 2009 and w[0].fit_dates[0].year == 2001


def test_partial_first_year_is_not_a_training_year():
    w = make_windows(pd.bdate_range("2003-06-02", "2020-12-31"))
    assert w[0].fit_dates[0].year == 2005 and w[0].test_year == 2013   # 2004 시작이면 2012(짝수) -> 2013 으로 민다


def test_tests_are_contiguous_and_disjoint(wins):
    allt = np.concatenate([w.test_dates.values for w in wins])
    assert len(np.unique(allt)) == len(allt)
    exp = CAL[CAL >= wins[0].test_dates[0]]
    assert np.array_equal(np.sort(allt), exp.values)


def test_purge_no_train_sample_in_gap(wins):
    """학습·검증 어느 표본도 테스트 시작 전 6거래일 안에 없고, 학습과 검증 사이도 6거래일 비어 있다."""
    for w in wins:
        p_test = CAL.get_loc(w.test_dates[0])
        gap = CAL[p_test - 6:p_test]
        assert len(gap) == 6
        assert not w.fit_dates.isin(gap).any() and not w.valid_dates.isin(gap).any()
        assert CAL.get_loc(w.valid_dates[-1]) == p_test - 7
        p_valid = CAL.get_loc(w.valid_dates[0])
        assert CAL.get_loc(w.fit_dates[-1]) == p_valid - 7
        assert len(w.valid_dates) == 252
        assert not w.fit_dates.isin(w.valid_dates).any()


def test_label_horizon_ends_before_next_segment(wins):
    """y5[t] 는 close[t+6] 까지 쓴다. 마지막 학습일의 t+6 이 검증 시작 전, 마지막 검증일의 t+6 이 테스트 시작 전."""
    for w in wins:
        assert CAL[CAL.get_loc(w.fit_dates[-1]) + 6] < w.valid_dates[0]
        assert CAL[CAL.get_loc(w.valid_dates[-1]) + 6] < w.test_dates[0]


def test_phase_of_dates():
    d = pd.DatetimeIndex(["2018-12-31", "2019-01-02"])
    assert list(phase_of_dates(d)) == ["dev", "confirm"]
