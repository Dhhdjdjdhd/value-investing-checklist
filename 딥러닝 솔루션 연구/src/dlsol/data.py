"""규약 파일(data/panel_*, feat_*, label_*)을 창 단위로 읽어 모델에 줄 표를 만든다.

kind="tab": 특징 표(feat) 행 + 정답.  kind="seq": 패널의 (date, ticker) 행 + 정답(원시 가격은 SeqStore 로).
메모리 절약을 위해 특징 파일은 필요한 날짜 범위만 읽는다(parquet 필터).
시험에서는 파일 대신 DataFrame 을 직접 넘길 수 있다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .splits import calendar_of

ROOT = Path(__file__).resolve().parents[2]   # 딥러닝 솔루션 연구/
DATA = ROOT / "data"
RESULTS = ROOT / "results"
KEYS = ["date", "ticker"]


def _norm(df):
    """날짜를 datetime64[ns], 종목을 object 문자열로 맞추고 (date, ticker) 순으로 정렬."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["ticker"] = df["ticker"].astype(object)
    return df.sort_values(KEYS, kind="stable").reset_index(drop=True)


class DataSource:
    def __init__(self, universe, kind, data_dir=None, panel=None, feat=None, label=None):
        assert kind in ("tab", "seq")
        self.universe, self.kind = universe, kind
        self.dir = Path(data_dir) if data_dir else DATA
        self._panel = None if panel is None else _norm(panel)
        self._feat = None if feat is None else _norm(feat)
        self._label = None if label is None else _norm(label)
        self._store = None
        self._cal = None

    def _path(self, what):
        return self.dir / f"{what}_{self.universe}.parquet"

    @property
    def panel(self):
        if self._panel is None:
            self._panel = _norm(pd.read_parquet(self._path("panel")))
        return self._panel

    @property
    def label(self):
        if self._label is None:
            self._label = _norm(pd.read_parquet(self._path("label"), columns=KEYS + ["y5", "y5_rank"]))
        return self._label

    @property
    def calendar(self):
        """거래일 달력. 패널이 있으면 패널 기준(백테스트와 같은 달력), 없으면 특징 파일 기준."""
        if self._cal is None:
            if self._panel is not None or self._path("panel").exists():
                d = self.panel["date"]
            elif self._feat is not None:
                d = self._feat["date"]
            else:
                d = pd.read_parquet(self._path("feat"), columns=["date"])["date"]
            self._cal = calendar_of(d)
        return self._cal

    @property
    def seqstore(self):
        if self._store is None:
            from .seqstore import SeqStore
            self._store = SeqStore(self.panel)
        return self._store

    def _base(self, d0, d1):
        d0, d1 = pd.Timestamp(d0), pd.Timestamp(d1)
        if self.kind == "seq":
            p = self.panel
            return p.loc[(p.date >= d0) & (p.date <= d1), KEYS].reset_index(drop=True)
        if self._feat is not None:
            f = self._feat
            return f[(f.date >= d0) & (f.date <= d1)].reset_index(drop=True)
        f = pd.read_parquet(self._path("feat"), filters=[("date", ">=", d0), ("date", "<=", d1)])
        return _norm(f)

    def frame(self, d0, d1, dates=None):
        """[d0, d1] 의 행. 열: date, ticker, (f_*), y5, y5_rank(없는 행은 NaN). dates 를 주면 그 날짜만."""
        b = self._base(d0, d1)
        if dates is not None:
            b = b[b["date"].isin(pd.DatetimeIndex(dates))].reset_index(drop=True)
        lab = self.label
        lab = lab[(lab.date >= pd.Timestamp(d0)) & (lab.date <= pd.Timestamp(d1))]
        out = b.merge(lab, on=KEYS, how="left", validate="one_to_one")
        assert len(out) == len(b)
        return out


def feature_cols(df):
    return [c for c in df.columns if c.startswith("f_")]


def shuffle_within_date(df, cols=("y5", "y5_rank"), seed=0):
    """정답 섞기 점검용: 같은 날 안에서 정답 열을 함께 섞는다."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    vals = out[list(cols)].to_numpy().copy()
    for idx in out.groupby("date").indices.values():
        vals[idx] = vals[rng.permutation(idx)]
    out[list(cols)] = vals
    return out
